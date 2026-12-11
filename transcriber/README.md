# Local Transcriber

Transcribe meeting recordings on your own machine. Comes with a **drag-and-drop
app window** (`python app.py`) and a **command line tool** (`python transcribe.py`). **Nothing is uploaded** — no
cloud, no API key, no SharePoint step. Point it at a video and it writes
`.txt`, `.srt` and `.md` transcripts.

This is the same pipeline used to produce the transcripts in `../transcripts/`,
packaged so you can run it locally.

---

## 1. Install (one time)

You need two things: **ffmpeg** and **Python 3.9+**.

### Windows

```powershell
winget install Gyan.FFmpeg
winget install Python.Python.3.11
```

**Close and reopen your terminal**, then:

```powershell
pip install -U openai-whisper
```

### macOS

```bash
brew install ffmpeg python
pip3 install -U openai-whisper
```

### Linux (Ubuntu/Debian)

```bash
sudo apt update && sudo apt install -y ffmpeg python3-pip
pip3 install -U openai-whisper
```

Check it worked:

```bash
ffmpeg -version
python -c "import whisper; print('ok')"
```

---

## 2. Use it — the app window

```bash
python app.py
```

Your browser opens with a drop zone. Drag in a video, pick the quality and
language, click **Transcribe**, watch the progress bar, then download the
`.txt`, `.srt` or `.md`. Transcripts are also saved to the `transcripts/` folder.

This is the easy option — no commands to remember after the first one.

Options: `--port 9000` to change the port, `--out DIR` to change where
transcripts are saved, `--no-browser` to not auto-open the browser.

---

## 3. Use it — the command line

```bash
python transcribe.py meeting.mp4
```

Output lands in a `transcripts/` folder next to where you run it.

### A whole folder at once

```bash
python transcribe.py "C:\Users\You\Recordings" --out transcripts
```

It picks up `.mp4 .mkv .mov .avi .webm .wmv .m4v .mp3 .wav .m4a .aac .flac .ogg`
and skips anything already transcribed.

### Common options

| Option | What it does |
|---|---|
| `--model medium` | Better accuracy, ~3× slower. Use for important or accented audio. |
| `--language en` | Skip auto-detect. **Use this on mixed Hindi/English audio** — it prevents garbled output. |
| `--start 00:10:00 --end 00:25:00` | Only transcribe part of a long recording. |
| `--formats txt srt` | Pick output formats (default: all three). |
| `--out DIR` | Where to write transcripts. |
| `--overwrite` | Redo files that already have a transcript. |
| `--chunk 10` | Minutes per chunk (default 10). Lower it on low-RAM machines. |
| `--no-filter` | Skip speech-band filtering — use for music or wide-band audio. |

### Examples

```bash
# Important client call — best quality
python transcribe.py client-call.mp4 --model medium --language en

# Just the middle section of a long recording
python transcribe.py all-hands.mp4 --start 00:30:00 --end 00:45:00

# Batch overnight
python transcribe.py ./december-meetings --out ./transcripts --model medium
```

---

## 4. Which model should I use?

| Model | Size | Speed (CPU) | When |
|---|---|---|---|
| `tiny` | 75 MB | very fast | quick drafts |
| `small` | 500 MB | ~4× realtime | **default** — fine for clear English meetings |
| `medium` | 1.5 GB | ~1.5× realtime | accented speech, names, important calls |
| `large` | 3 GB | slower than realtime | only with a GPU |

Models download automatically on first use and are cached in
`~/.cache/whisper` (Windows: `C:\Users\You\.cache\whisper`).

A 30-minute meeting with `small` takes roughly 7–10 minutes on a normal laptop.
With an NVIDIA GPU it is several times faster automatically.

---

## 5. What it handles for you

These are all real failure modes hit while transcribing the recordings in this
repo — the tool now deals with each one:

- **Silent recordings.** Some screen recordings capture video but no audio.
  Whisper invents filler text (`you you you...`) on silence. The tool detects a
  digitally silent track and refuses instead of producing a fake transcript.
- **Quiet audio.** Speech-band filtering plus loudness normalisation before
  transcribing, so quiet meeting audio still works. You get a warning if it's
  unusually quiet.
- **Long recordings.** Audio is split into 10-minute chunks and timestamps are
  stitched back together, so an 11-hour file works the same as a 10-minute one.
- **Interruptions.** Progress is checkpointed after every chunk. If you close
  the laptop or hit Ctrl+C, rerunning the same command resumes where it left off.
- **Repetition loops.** `condition_on_previous_text` is disabled, which stops
  Whisper's runaway repeat output on difficult audio.
- **Quality reporting.** Each run prints how many segments look degenerate, so
  you know whether to trust the result or rerun with `--model medium`.

---

## 6. Troubleshooting

**`ffmpeg not found`** — install it (section 1) and **reopen your terminal**.
On Windows the PATH only updates in new terminal windows.

**`No module named whisper`** — your `pip` and `python` may be different
installs. Use `python -m pip install -U openai-whisper`.

**`SHA256 checksum does not match`** — a corrupted model download. Delete the
cache folder and rerun:
```bash
rm -rf ~/.cache/whisper          # Windows: rmdir /s C:\Users\You\.cache\whisper
```

**Garbled text / wrong script** — Whisper misdetected the language. Rerun with
`--language en` (or `hi`, `de`, …).

**Very slow** — use `--model small` or `tiny`. CPU transcription is roughly
realtime-to-4×-faster depending on the model.

**Out of memory** — lower `--chunk 5` and use a smaller model.

**Poor accuracy on names/numbers** — use `--model medium` and set `--language`.
Whisper is genuinely unreliable on long strings of digits and uncommon proper
nouns; don't rely on it for things like ID numbers without checking.

---

## 7. Privacy

Everything runs on your machine. The only network access is the one-time model
download from OpenAI's CDN. Your recordings never leave your computer.
