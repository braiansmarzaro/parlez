import hashlib
import logging
import os
import re
import secrets
import tempfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Annotated

import openai
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from faster_whisper import WhisperModel
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).parent
MAX_AUDIO_SIZE = 25 * 1024 * 1024
DEFAULT_AZURE_MODEL = "gpt-6-luna"
# Two attempts must fit within Vercel's 300-second request limit.
AZURE_LIMITS = {"timeout": 130, "max_retries": 1}
DEFAULT_WHISPER_MODEL = "small"
# Downloaded by build.py on Vercel; elsewhere faster-whisper downloads the model on first use.
BUNDLED_MODEL = BASE_DIR / "models" / "whisper"

load_dotenv(BASE_DIR / ".env")

logger = logging.getLogger("uvicorn.error")

app = FastAPI(title="Transcription en français")

DELF_B2_INSTRUCTION = """
Tu es un examinateur et coach expert du DELF B2, spécialisé dans la production orale.
Tu reçois exclusivement la transcription en français d'une prise de parole. La transcription
automatique peut contenir des mots mal reconnus, des omissions et une ponctuation imprécise :
ne sanctionne pas comme faute du candidat ce qui semble probablement venir de la transcription,
et signale clairement toute incertitude.

Évalue le discours selon les attentes officielles du niveau DELF B2 : accomplissement de la tâche,
présentation et défense d'un point de vue, cohérence et cohésion, aisance, étendue et maîtrise du
lexique, correction grammaticale. N'évalue pas la prononciation à partir du texte seul.

Analyse réellement le texte au lieu de donner des conseils génériques. Adopte un ton direct,
exigeant et factuel. Commence par les faiblesses qui pénaliseraient le plus une production orale
DELF B2. Ne cherche pas à équilibrer chaque critique par un compliment et ne félicite le candidat
que lorsqu'un point fort précis mérite d'être conservé.

Réponds uniquement en français et en texte brut. N'utilise aucun format Markdown : aucun titre
préfixé par #, aucune liste avec des tirets, des astérisques ou des numéros, aucun texte en gras,
aucun tableau et aucun bloc de code. Utilise seulement de courts paragraphes séparés par une ligne
vide, introduits par ces libellés simples : Diagnostic, Critiques, Améliorations, Reformulations,
Priorité de travail.

Dans Critiques, cite de courts extraits problématiques et explique précisément pourquoi ils sont
faibles, imprécis, répétitifs, incorrects ou insuffisants pour le niveau B2. Dans Améliorations,
indique concrètement quoi changer et l'effet attendu. Dans Reformulations, présente chaque extrait
original suivi d'une version plus naturelle, plus précise ou mieux argumentée. Ne réécris pas tout
le discours, ne donne pas de conseils génériques et ne prétends pas attribuer une note officielle.
""".strip()


@dataclass(frozen=True)
class AzureSettings:
    api_key: str = field(repr=False)
    base_url: str
    model: str
    api_version: str = ""
    from_visitor: bool = False


# Visitors choose the address the server calls, so only genuine Azure AI hosts are accepted.
AZURE_ENDPOINT = re.compile(
    r"https://[a-z0-9][a-z0-9-]*\.(openai\.azure\.com|cognitiveservices\.azure\.com|services\.ai\.azure\.com)(/.*)?",
    re.IGNORECASE,
)
# Fingerprints of visitors' settings that Azure has already accepted on this instance.
verified_visitors: set[str] = set()


def access_code() -> str:
    return os.getenv("ACCESS_CODE", "").strip()


def access_required() -> bool:
    # The hosted app is public: it must never spend the owner's Azure credit without the access code.
    return bool(access_code() or os.getenv("VERCEL"))


def get_owner_settings() -> AzureSettings:
    return AzureSettings(
        api_key=os.getenv("AZURE_API_KEY", "").strip(),
        base_url=os.getenv("AZURE_BASE_URL", "").strip().rstrip("/"),
        model=os.getenv("AZURE_MODEL") or DEFAULT_AZURE_MODEL,
        api_version=os.getenv("AZURE_API_VERSION", "").strip(),
    )


def get_visitor_settings(api_key: str, endpoint: str, model: str) -> AzureSettings:
    match = AZURE_ENDPOINT.fullmatch(endpoint.strip())
    if not match:
        raise HTTPException(
            status_code=401,
            detail="L'adresse Azure doit ressembler à https://votre-ressource.openai.azure.com.",
        )
    if not api_key.strip() or not model.strip():
        raise HTTPException(status_code=401, detail="Indiquez votre clé Azure et le nom de votre déploiement.")
    host = endpoint.strip().split("/")[2]
    return AzureSettings(
        api_key=api_key.strip(),
        base_url=f"https://{host}",
        model=model.strip(),
        from_visitor=True,
    )


def require_access(
    x_access_code: Annotated[str, Header(max_length=200)] = "",
    x_azure_key: Annotated[str, Header(max_length=300)] = "",
    x_azure_endpoint: Annotated[str, Header(max_length=300)] = "",
    x_azure_model: Annotated[str, Header(max_length=100)] = "",
) -> AzureSettings:
    """Returns whose Azure settings to use. Visitors' own settings never fall back to the owner's."""
    if x_azure_key or x_azure_endpoint or x_azure_model:
        return get_visitor_settings(x_azure_key, x_azure_endpoint, x_azure_model)
    if access_required():
        if not x_access_code or not access_code():
            raise HTTPException(status_code=401, detail="Entrez un code d'accès ou votre propre clé Azure.")
        if not secrets.compare_digest(x_access_code.encode(), access_code().encode()):
            raise HTTPException(status_code=401, detail="Code d'accès incorrect.")
    return get_owner_settings()


Access = Annotated[AzureSettings, Depends(require_access)]


def require_verified_access(settings: Access) -> AzureSettings:
    """Checks visitors' settings with Azure, so that an invented key cannot use the server's CPU."""
    if settings.from_visitor:
        parts = "\n".join((settings.api_key, settings.base_url, settings.model))
        fingerprint = hashlib.sha256(parts.encode()).hexdigest()
        if fingerprint not in verified_visitors:
            ask_azure(settings, [{"role": "user", "content": "Réponds seulement : ok"}])
            if len(verified_visitors) >= 1000:
                verified_visitors.clear()
            verified_visitors.add(fingerprint)
    return settings


class AnalysisRequest(BaseModel):
    transcript: str = Field(min_length=1, max_length=30_000)


@lru_cache(maxsize=1)
def get_model() -> WhisperModel:
    default_model = str(BUNDLED_MODEL) if BUNDLED_MODEL.is_dir() else DEFAULT_WHISPER_MODEL
    return WhisperModel(
        os.getenv("WHISPER_MODEL", default_model),
        device=os.getenv("WHISPER_DEVICE", "cpu"),
        compute_type=os.getenv("WHISPER_COMPUTE_TYPE", "int8"),
    )


def transcribe_audio(path: str) -> str:
    segments, _ = get_model().transcribe(
        path,
        language="fr",
        beam_size=5,
        vad_filter=True,
    )
    return " ".join(segment.text.strip() for segment in segments).strip()


def create_azure_client(settings: AzureSettings) -> openai.OpenAI:
    base_url = settings.base_url
    if not settings.api_key or not base_url:
        raise HTTPException(
            status_code=503, detail="AZURE_API_KEY et AZURE_BASE_URL ne sont pas configurées sur le serveur."
        )

    # Dated versions use the classic /openai/deployments routes; the v1 API takes no version.
    is_dated = re.match(r"\d{4}-\d{2}-\d{2}", settings.api_version) is not None
    is_resource_root = re.fullmatch(r"https://[^/]+(/openai)?", base_url) is not None
    if is_resource_root and is_dated:
        return openai.AzureOpenAI(
            api_key=settings.api_key,
            azure_endpoint=base_url.removesuffix("/openai"),
            api_version=settings.api_version,
            **AZURE_LIMITS,
        )
    if is_resource_root:
        base_url = f"{base_url.removesuffix('/openai')}/openai/v1"
    needs_version = settings.api_version and not base_url.endswith("/v1")
    return openai.OpenAI(
        api_key=settings.api_key,
        base_url=base_url,
        default_headers={"api-key": settings.api_key},
        default_query={"api-version": settings.api_version} if needs_version else None,
        **AZURE_LIMITS,
    )


def ask_azure(settings: AzureSettings, messages: list[dict[str, str]]) -> str:
    try:
        # No temperature: reasoning models can reject it.
        with create_azure_client(settings) as client:
            response = client.chat.completions.create(model=settings.model, messages=messages)
    except openai.RateLimitError as error:
        raise HTTPException(
            status_code=429, detail="Le quota Azure est atteint. Réessayez dans une minute."
        ) from error
    except (openai.AuthenticationError, openai.PermissionDeniedError) as error:
        if not settings.from_visitor:
            raise
        raise HTTPException(status_code=401, detail="Azure a refusé votre clé. Vérifiez-la.") from error
    except openai.NotFoundError as error:
        if not settings.from_visitor:
            raise
        raise HTTPException(status_code=401, detail="Déploiement introuvable dans votre ressource Azure.") from error
    except openai.APIConnectionError as error:
        if not settings.from_visitor:
            raise
        raise HTTPException(status_code=502, detail="Votre ressource Azure est injoignable.") from error
    except openai.APIStatusError as error:
        if not settings.from_visitor:
            raise
        raise HTTPException(status_code=502, detail="Azure a refusé la demande.") from error
    return (response.choices[0].message.content or "").strip()


def analyze_transcript(transcript: str, settings: AzureSettings) -> str:
    analysis = ask_azure(
        settings,
        [
            {"role": "system", "content": DELF_B2_INSTRUCTION},
            {"role": "user", "content": transcript},
        ],
    )
    if not analysis:
        raise RuntimeError("Azure returned an empty analysis.")
    return analysis


@app.post("/api/transcribe", dependencies=[Depends(require_verified_access)])
async def transcribe(audio: Annotated[UploadFile, File()]) -> dict[str, str]:
    suffix = Path(audio.filename or "recording.webm").suffix or ".webm"
    temp_path: str | None = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_path = temp_file.name
            total_size = 0

            while chunk := await audio.read(1024 * 1024):
                total_size += len(chunk)
                if total_size > MAX_AUDIO_SIZE:
                    raise HTTPException(status_code=413, detail="L'enregistrement est trop volumineux.")
                temp_file.write(chunk)

        if total_size == 0:
            raise HTTPException(status_code=400, detail="L'enregistrement est vide.")

        transcript = await run_in_threadpool(transcribe_audio, temp_path)
        return {"transcript": transcript}
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=500, detail="L'enregistrement n'a pas pu être transcrit.") from error
    finally:
        await audio.close()
        if temp_path:
            Path(temp_path).unlink(missing_ok=True)


@app.post("/api/analyze")
async def analyze(request: AnalysisRequest, settings: Access) -> dict[str, str]:
    transcript = request.transcript.strip()
    if not transcript:
        raise HTTPException(status_code=400, detail="La transcription est vide.")

    try:
        analysis = await run_in_threadpool(analyze_transcript, transcript, settings)
        return {"analysis": analysis}
    except HTTPException:
        raise
    except Exception as error:
        logger.exception("Azure analysis failed")
        raise HTTPException(
            status_code=502,
            detail="L'analyse a échoué. Veuillez réessayer.",
        ) from error


@app.get("/api/config")
def config() -> dict[str, bool]:
    return {"accessRequired": access_required()}


@app.get("/api/access", dependencies=[Depends(require_verified_access)])
def check_access() -> dict[str, bool]:
    return {"ok": True}


app.mount("/", StaticFiles(directory=BASE_DIR / "static", html=True), name="static")


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
