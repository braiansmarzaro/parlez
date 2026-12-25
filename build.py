"""Downloads the Whisper model at build time so that the hosted app never fetches it at runtime."""

from faster_whisper import download_model

from main import BUNDLED_MODEL, DEFAULT_WHISPER_MODEL

if __name__ == "__main__":
    download_model(DEFAULT_WHISPER_MODEL, output_dir=str(BUNDLED_MODEL))
    print(f"Whisper {DEFAULT_WHISPER_MODEL} saved to {BUNDLED_MODEL}")
