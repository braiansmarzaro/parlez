# French Transcription

A web app that records French speech in the browser, transcribes it, and coaches you for the DELF B2 speaking exam.

## Run

```powershell
uv sync
uv run python main.py
```

Open <http://127.0.0.1:8000>, allow microphone access, and press **Record**. The first transcription downloads the Whisper model and takes longer.

`faster-whisper` transcribes on the server, so recordings are not sent to a third-party AI service. The browser splits long recordings at silences into parts of up to a minute and sends them one by one.

After stopping a recording, select **Télécharger le MP3** to download it as a 128 kbps MP3, even if transcription fails. The browser does the conversion with [lamejs](https://github.com/gideonstele/lamejs) (LGPL-3.0), so FFmpeg is not needed.

## Analysis with Microsoft Foundry

Add your Azure settings to `.env`:

```dotenv
AZURE_API_KEY=
AZURE_BASE_URL=https://your-resource.openai.azure.com
AZURE_API_VERSION=
# gpt-6-luna or DeepSeek-V4.1-Flash-1017: the name of your deployment
AZURE_MODEL=gpt-6-luna
```

- With a resource address and a dated `AZURE_API_VERSION`, the app calls the classic `/openai/deployments` API.
- With a resource address and no version (or `v1`), it calls the `/openai/v1` API.
- Any other `AZURE_BASE_URL` is used as is.

After a transcription, you can correct recognition errors and select **Analyser mon discours**. The coach treats the text as an error-prone transcription, follows DELF B2 oral-production criteria, and responds only in French.

## Deploy to Vercel

Pushing to `main` deploys to production. During the build, `build.py` downloads the Whisper model into the function. The result is about 1 GB, so it relies on Vercel's large functions (beta).

Set `AZURE_API_KEY`, `AZURE_BASE_URL`, `AZURE_API_VERSION`, `AZURE_MODEL` and `ACCESS_CODE` in the Vercel project. To transcribe or analyse, visitors need one of these:

- **The access code**, which uses your Azure credit. Use a long, random code; without `ACCESS_CODE`, this option is closed.
- **Their own API key** from OpenAI, Google Gemini or Azure (Azure also needs the resource address and deployment name). These stay in their browser and are sent with each request; the server never stores them and never falls back to your key. A small test request checks them with the provider first.

Locally, access is only restricted if you set `ACCESS_CODE`.

Transcription takes about 30 seconds of CPU per minute of speech on Vercel's Hobby plan, which includes 4 CPU hours a month.

## Whisper options

The app uses the `small` model on CPU by default. You can change the model or runtime with environment variables:

```powershell
$env:WHISPER_MODEL = "medium"
$env:WHISPER_DEVICE = "cuda"
$env:WHISPER_COMPUTE_TYPE = "float16"
uv run python main.py
```
