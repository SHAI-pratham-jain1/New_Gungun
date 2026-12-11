#!/usr/bin/env python3
"""
Local audio/video transcriber — ffmpeg + OpenAI Whisper, fully offline.

No uploads, no API keys, no cloud. Point it at a file or folder and it writes
.txt, .srt and .md transcripts next to an output directory of your choosing.

Usage:
    python transcribe.py meeting.mp4
    python transcribe.py meeting.mp4 --model medium --language en
    python transcribe.py ./recordings --out ./transcripts
    python transcribe.py meeting.mp4 --start 00:10:00 --end 00:25:00

Run `python transcribe.py --help` for all options.
"""

import argparse
import collections
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import timedelta

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".wmv", ".m4v", ".mpg", ".mpeg"}
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wma", ".aiff"}
MEDIA_EXTS = VIDEO_EXTS | AUDIO_EXTS

# Audio below this mean level is treated as "no usable speech".
SILENCE_MEAN_DB = -70.0

# Speech-band filter + loudness normalisation. Makes quiet meeting audio usable.
AUDIO_FILTER = "highpass=f=200,lowpass=f=3000,loudnorm=I=-16:LRA=11:TP=-1.5"


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #

def die(msg, code=1):
    print(f"\nERROR: {msg}", file=sys.stderr)
    sys.exit(code)


def have(binary):
    return shutil.which(binary) is not None


def run(cmd, **kw):
    """Run a command, raising a readable error if it fails."""
    kw.setdefault("stdout", subprocess.PIPE)
    kw.setdefault("stderr", subprocess.PIPE)
    proc = subprocess.run(cmd, **kw)
    if proc.returncode != 0:
        err = (proc.stderr or b"").decode("utf-8", "replace")[-1500:]
        raise RuntimeError(f"command failed: {' '.join(str(c) for c in cmd)}\n{err}")
    return proc


def fmt_timestamp(seconds):
    """Seconds -> SRT timestamp (HH:MM:SS,mmm)."""
    total = max(0.0, float(seconds))
    h = int(total // 3600)
    m = int((total % 3600) // 60)
    s = int(total % 60)
    ms = int(round((total - int(total)) * 1000))
    if ms == 1000:  # rounding carry
        ms = 0
        s += 1
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def human_duration(seconds):
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}h {m}m {s}s" if h else f"{m}m {s}s"


# --------------------------------------------------------------------------- #
# ffmpeg / ffprobe
# --------------------------------------------------------------------------- #

def probe_duration(path):
    out = run([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]).stdout.decode().strip()
    try:
        return float(out)
    except ValueError:
        raise RuntimeError(f"could not read duration from {path} (is it a media file?)")


def has_audio_stream(path):
    out = run([
        "ffprobe", "-v", "error",
        "-select_streams", "a",
        "-show_entries", "stream=index",
        "-of", "csv=p=0",
        str(path),
    ]).stdout.decode().strip()
    return bool(out)


def extract_audio(src, dest_wav, start=None, end=None, raw=False):
    """Extract mono 16 kHz WAV. Whisper wants exactly this."""
    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    if start:
        cmd += ["-ss", start]
    cmd += ["-i", str(src)]
    if end:
        cmd += ["-to", end]
    cmd += ["-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1"]
    if not raw:
        cmd += ["-af", AUDIO_FILTER]
    cmd += [str(dest_wav)]
    run(cmd)


def measure_level(wav):
    """Return (mean_db, max_db). -91 dB means digital silence."""
    proc = subprocess.run(
        ["ffmpeg", "-i", str(wav), "-af", "volumedetect", "-f", "null", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    text = proc.stderr.decode("utf-8", "replace")
    mean = re.search(r"mean_volume:\s*(-?[\d.]+) dB", text)
    peak = re.search(r"max_volume:\s*(-?[\d.]+) dB", text)
    return (
        float(mean.group(1)) if mean else None,
        float(peak.group(1)) if peak else None,
    )


def split_chunks(wav, chunk_dir, seconds):
    os.makedirs(chunk_dir, exist_ok=True)
    for stale in glob.glob(os.path.join(chunk_dir, "chunk_*.wav")):
        os.remove(stale)
    run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(wav),
        "-f", "segment", "-segment_time", str(seconds), "-c", "copy",
        os.path.join(chunk_dir, "chunk_%04d.wav"),
    ])
    return sorted(glob.glob(os.path.join(chunk_dir, "chunk_*.wav")))


# --------------------------------------------------------------------------- #
# output writers
# --------------------------------------------------------------------------- #

def write_outputs(base, title, segments, texts, formats):
    written = []
    if "txt" in formats:
        p = f"{base}.txt"
        with open(p, "w", encoding="utf-8") as f:
            f.write("\n".join(texts).strip() + "\n")
        written.append(p)
    if "srt" in formats:
        p = f"{base}.srt"
        with open(p, "w", encoding="utf-8") as f:
            for i, seg in enumerate(segments, 1):
                f.write(f"{i}\n{fmt_timestamp(seg['start'])} --> {fmt_timestamp(seg['end'])}\n")
                f.write(f"{seg['text'].strip()}\n\n")
        written.append(p)
    if "md" in formats:
        p = f"{base}.md"
        with open(p, "w", encoding="utf-8") as f:
            f.write(f"# Transcript: {title}\n\n")
            for seg in segments:
                f.write(f"[{fmt_timestamp(seg['start'])}] {seg['text'].strip()}\n\n")
        written.append(p)
    return written


def quality_report(segments):
    """Flag the two failure modes Whisper actually hits: repetition loops and
    stray non-Latin script from language misdetection."""
    if not segments:
        return "no segments produced"
    def degenerate(text):
        words = text.split()
        if len(words) < 6:
            return False
        top = collections.Counter(words).most_common(1)[0][1]
        return top / len(words) > 0.5
    bad = sum(1 for s in segments if degenerate(s["text"]))
    non_latin = sum(1 for s in segments if re.search(r"[ऀ-ॿ؀-ۿ一-鿿]", s["text"]))
    pct = 100 * bad / len(segments)
    note = f"{len(segments)} segments | repetition artifacts: {bad} ({pct:.0f}%)"
    if non_latin:
        note += f" | non-Latin script in {non_latin} segments"
    if pct > 10:
        note += "\n  NOTE: high repetition — try --model medium, or set --language explicitly."
    return note


# --------------------------------------------------------------------------- #
# core
# --------------------------------------------------------------------------- #

def transcribe_file(path, args, model):
    name = os.path.splitext(os.path.basename(path))[0]
    safe = re.sub(r"[^\w\-.]+", "_", name).strip("_") or "transcript"
    base = os.path.join(args.out, safe)

    if not args.overwrite and os.path.exists(f"{base}.txt"):
        print(f"  skipping — {base}.txt exists (use --overwrite to redo)")
        return True

    print(f"\n{'=' * 70}\n{os.path.basename(path)}\n{'=' * 70}")

    if not has_audio_stream(path):
        print("  SKIPPED: file has no audio stream at all — nothing to transcribe.")
        return False

    duration = probe_duration(path)
    print(f"  duration : {human_duration(duration)}")

    work = tempfile.mkdtemp(prefix="transcribe_")
    state_path = os.path.join(args.out, f".{safe}.state.json")
    try:
        wav = os.path.join(work, "audio.wav")
        print("  extracting audio ...")
        extract_audio(path, wav, start=args.start, end=args.end, raw=args.no_filter)

        mean_db, peak_db = measure_level(wav)
        if mean_db is not None:
            print(f"  level    : mean {mean_db} dB, peak {peak_db} dB")

        # The Alissa/Abhishek case: an audio track that is all zeros. Whisper
        # hallucinates filler ("you you you...") on silence, so refuse instead.
        if mean_db is not None and mean_db <= SILENCE_MEAN_DB:
            print("  SKIPPED: audio track is silent (digital zero) — no speech to transcribe.")
            print("           The recording was likely made with no mic / system audio source.")
            return False
        if mean_db is not None and mean_db < -45:
            print("  WARNING: audio is very quiet; results may be poor.")

        audio_len = probe_duration(wav)
        chunk_seconds = args.chunk * 60
        if audio_len > chunk_seconds:
            chunks = split_chunks(wav, os.path.join(work, "chunks"), chunk_seconds)
        else:
            chunks = [wav]
        print(f"  chunks   : {len(chunks)}")

        state = {"done": 0, "offset": 0.0, "segments": [], "texts": []}
        if args.resume and os.path.exists(state_path):
            try:
                saved = json.load(open(state_path, encoding="utf-8"))
                if saved.get("total") == len(chunks):
                    state = saved
                    print(f"  resuming from chunk {state['done'] + 1}")
            except Exception:
                pass

        opts = {
            "verbose": False,
            "fp16": False,
            # Prevents the runaway repetition loops seen on hard audio.
            "condition_on_previous_text": False,
        }
        if args.language:
            opts["language"] = args.language

        for i in range(state["done"], len(chunks)):
            print(f"  [{i + 1}/{len(chunks)}] transcribing ...", flush=True)
            result = model.transcribe(chunks[i], **opts)
            for seg in result["segments"]:
                state["segments"].append({
                    "start": seg["start"] + state["offset"],
                    "end": seg["end"] + state["offset"],
                    "text": seg["text"].strip(),
                })
            state["texts"].append(result["text"].strip())
            state["offset"] += probe_duration(chunks[i])
            state["done"] = i + 1
            state["total"] = len(chunks)
            if args.resume:
                with open(state_path, "w", encoding="utf-8") as f:
                    json.dump(state, f)
            # Keep a usable partial transcript on disk at all times.
            with open(f"{base}.txt", "w", encoding="utf-8") as f:
                f.write("\n".join(state["texts"]).strip() + "\n")

        files = write_outputs(base, name, state["segments"], state["texts"], args.formats)
        words = sum(len(t.split()) for t in state["texts"])
        print(f"  quality  : {quality_report(state['segments'])}")
        print(f"  words    : {words}")
        for f in files:
            print(f"  wrote    : {f}")
        if os.path.exists(state_path):
            os.remove(state_path)
        return True

    finally:
        shutil.rmtree(work, ignore_errors=True)


def collect_inputs(target):
    if os.path.isfile(target):
        return [target]
    if os.path.isdir(target):
        found = [
            os.path.join(target, f)
            for f in sorted(os.listdir(target))
            if os.path.splitext(f)[1].lower() in MEDIA_EXTS
        ]
        return found
    die(f"not found: {target}")


def main():
    ap = argparse.ArgumentParser(
        description="Transcribe audio/video locally with Whisper. No cloud, no API key.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""examples:
  python transcribe.py meeting.mp4
  python transcribe.py meeting.mp4 --model medium
  python transcribe.py ./recordings --out ./transcripts
  python transcribe.py call.mp4 --language en --formats txt srt
  python transcribe.py long.mp4 --start 00:10:00 --end 00:25:00
""",
    )
    ap.add_argument("input", help="media file, or a folder of media files")
    ap.add_argument("--out", default="transcripts", help="output directory (default: transcripts)")
    ap.add_argument("--model", default="small",
                    choices=["tiny", "base", "small", "medium", "large", "turbo"],
                    help="Whisper model. small=fast/decent, medium=slower/better (default: small)")
    ap.add_argument("--language", default=None,
                    help="force language code (en, hi, de ...). Omit to auto-detect. "
                         "Setting it helps a lot on mixed-language audio.")
    ap.add_argument("--formats", nargs="+", default=["txt", "srt", "md"],
                    choices=["txt", "srt", "md"], help="output formats (default: all three)")
    ap.add_argument("--chunk", type=int, default=10,
                    help="split audio into N-minute chunks (default: 10)")
    ap.add_argument("--start", default=None, help="start offset, e.g. 00:05:00")
    ap.add_argument("--end", default=None, help="end offset, e.g. 00:20:00")
    ap.add_argument("--no-filter", action="store_true",
                    help="skip the speech filter/normalisation (use for music or wide-band audio)")
    ap.add_argument("--overwrite", action="store_true", help="redo files that already have a .txt")
    ap.add_argument("--no-resume", dest="resume", action="store_false",
                    help="do not save/restore per-chunk progress")
    args = ap.parse_args()

    if not have("ffmpeg") or not have("ffprobe"):
        die("ffmpeg/ffprobe not found on PATH.\n"
            "  Windows : winget install Gyan.FFmpeg   (then reopen the terminal)\n"
            "  macOS   : brew install ffmpeg\n"
            "  Linux   : sudo apt install ffmpeg")

    try:
        import whisper
    except ImportError:
        die("the whisper package is not installed.\n"
            "  pip install -U openai-whisper")

    files = collect_inputs(args.input)
    if not files:
        die(f"no media files found in {args.input}")

    os.makedirs(args.out, exist_ok=True)

    print(f"loading Whisper '{args.model}' model (first run downloads it) ...")
    model = whisper.load_model(args.model)

    ok = skipped = 0
    for path in files:
        try:
            if transcribe_file(path, args, model):
                ok += 1
            else:
                skipped += 1
        except KeyboardInterrupt:
            print("\ninterrupted — progress is saved, rerun to resume.")
            sys.exit(130)
        except Exception as exc:
            skipped += 1
            print(f"  FAILED: {exc}")

    print(f"\n{'=' * 70}")
    print(f"done — {ok} transcribed, {skipped} skipped/failed. Output in: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
