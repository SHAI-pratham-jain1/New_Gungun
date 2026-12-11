#!/usr/bin/env bash
# One-time setup for macOS / Linux.
set -e
echo "==> checking ffmpeg"
if ! command -v ffmpeg >/dev/null 2>&1; then
  if command -v brew >/dev/null 2>&1; then brew install ffmpeg
  elif command -v apt >/dev/null 2>&1; then sudo apt update && sudo apt install -y ffmpeg
  else echo "Install ffmpeg manually: https://ffmpeg.org/download.html"; exit 1; fi
else echo "    ffmpeg present"; fi

echo "==> installing openai-whisper"
python3 -m pip install -U openai-whisper

echo "==> verifying"
ffmpeg -version | head -1
python3 -c "import whisper; print('whisper ok')"
echo
echo "Done.  Try:  python3 transcribe.py yourvideo.mp4"
