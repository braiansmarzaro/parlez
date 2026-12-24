# French Transcription

A web app that records French speech in the browser, transcribes it, and coaches you for the DELF B2 speaking exam.

## Run

```powershell
uv sync --extra whisper
uv run --extra whisper python main.py
```

Open <http://127.0.0.1:8000>, allow microphone access, and press **Record**.

There are two transcription backends:

- With the `whisper` extra, `faster-whisper` transcribes on your machine. The first transcription downloads the model and takes longer.
- Without it (plain `uv sync`), the recording is sent to Gemini for transcription. This is what the Vercel deployment uses, and it requires a Gemini key.

After stopping a recording, select **Télécharger le MP3** to download it as a 128 kbps MP3, even if transcription fails. The browser does the conversion with [lamejs](https://github.com/gideonstele/lamejs) (LGPL-3.0), so FFmpeg is not needed.

## Deploy to Vercel

Vercel detects the FastAPI app in `main.py` and installs only the main dependencies. Pushing to `main` deploys to production.

Visitors enter their own Gemini key on the page. It is kept in their browser's local storage and sent with their requests; the server uses it for that request only and does not store it. On Vercel the server ignores `GEMINI_API_KEY`, so the owner's key is never spent, even if one is set there.

Vercel limits uploads to 4.5 MB, about 18 minutes of speech at the 32 kbps the app records.

## Configuration

To enable the French DELF B2 speaking analysis, enter a Gemini API key on the page or, when running locally, add it to `.env`:

```dotenv
GEMINI_API_KEY=your_api_key_here
```

After a transcription, you can correct recognition errors and select **Analyser avec Gemini**. The coach treats the text as an error-prone transcription, follows DELF B2 oral-production criteria, and responds only in French. The default model is `gemini-3.5-flash-lite`; set `GEMINI_MODEL` in `.env` to use another Gemini model.

With the `whisper` extra, the app uses the `small` model on CPU by default. You can change the model or runtime with environment variables:

```powershell
$env:WHISPER_MODEL = "medium"
$env:WHISPER_DEVICE = "cuda"
$env:WHISPER_COMPUTE_TYPE = "float16"
uv run --extra whisper python main.py
```
