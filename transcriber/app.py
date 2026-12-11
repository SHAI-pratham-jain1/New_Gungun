#!/usr/bin/env python3
"""
Local Transcriber — web interface.

Starts a small server on your own machine and opens a page in your browser.
Drag in a video, pick the options, watch it run, download the transcript.

Nothing is uploaded anywhere: the server is on localhost and the audio never
leaves your computer.

    python app.py              # opens http://127.0.0.1:8765
    python app.py --port 9000  # different port
    python app.py --no-browser # don't auto-open the browser

Only the Python standard library is used here, so the install stays exactly the
same as for the command line tool (ffmpeg + openai-whisper).
"""

import argparse
import glob
import html
import json
import os
import re
import shutil
import tempfile
import threading
import time
import traceback
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import transcribe as T

MAX_UPLOAD = 16 * 1024 * 1024 * 1024  # 16 GB
OUT_DIR = os.path.abspath("transcripts")

JOBS = {}
JOBS_LOCK = threading.Lock()
MODEL_CACHE = {}
MODEL_LOCK = threading.Lock()
# Whisper models are not safe to call concurrently; one job at a time.
RUN_LOCK = threading.Lock()


# --------------------------------------------------------------------------- #
# job handling
# --------------------------------------------------------------------------- #

def new_job(filename):
    job_id = uuid.uuid4().hex[:12]
    with JOBS_LOCK:
        JOBS[job_id] = {
            "id": job_id,
            "filename": filename,
            "state": "queued",
            "message": "waiting to start",
            "percent": 0,
            "chunk": 0,
            "chunks": 0,
            "words": 0,
            "quality": "",
            "duration": "",
            "level": "",
            "preview": "",
            "files": {},
            "error": "",
        }
    return job_id


def update(job_id, **kw):
    with JOBS_LOCK:
        if job_id in JOBS:
            JOBS[job_id].update(kw)


def snapshot(job_id):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        return dict(job) if job else None


def get_model(name):
    with MODEL_LOCK:
        if name not in MODEL_CACHE:
            import whisper
            MODEL_CACHE[name] = whisper.load_model(name)
        return MODEL_CACHE[name]


def run_job(job_id, src_path, original_name, opts):
    """Transcribe one file, publishing progress into JOBS."""
    work = tempfile.mkdtemp(prefix="transcribe_ui_")
    try:
        with RUN_LOCK:
            update(job_id, state="running", message="checking file", percent=2)

            if not T.has_audio_stream(src_path):
                update(job_id, state="skipped", percent=100,
                       message="This file has no audio track at all — nothing to transcribe.")
                return

            duration = T.probe_duration(src_path)
            update(job_id, duration=T.human_duration(duration),
                   message="extracting audio", percent=5)

            wav = os.path.join(work, "audio.wav")
            T.extract_audio(src_path, wav,
                            start=opts.get("start") or None,
                            end=opts.get("end") or None)

            mean_db, peak_db = T.measure_level(wav)
            if mean_db is not None:
                update(job_id, level=f"mean {mean_db} dB, peak {peak_db} dB")

            if mean_db is not None and mean_db <= T.SILENCE_MEAN_DB:
                update(job_id, state="skipped", percent=100,
                       message="The audio track is completely silent, so there is no speech to "
                               "transcribe. The recording was most likely made without a "
                               "microphone or system-audio source selected.")
                return

            audio_len = T.probe_duration(wav)
            chunk_seconds = int(opts.get("chunk", 10)) * 60
            if audio_len > chunk_seconds:
                chunks = T.split_chunks(wav, os.path.join(work, "chunks"), chunk_seconds)
            else:
                chunks = [wav]

            update(job_id, chunks=len(chunks),
                   message=f"loading the {opts['model']} model", percent=8)
            model = get_model(opts["model"])

            kwargs = {"verbose": False, "fp16": False, "condition_on_previous_text": False}
            if opts.get("language"):
                kwargs["language"] = opts["language"]

            segments, texts, offset = [], [], 0.0
            for i, chunk in enumerate(chunks):
                update(job_id, chunk=i + 1,
                       message=f"transcribing part {i + 1} of {len(chunks)}",
                       percent=10 + int(85 * i / len(chunks)))
                result = model.transcribe(chunk, **kwargs)
                for seg in result["segments"]:
                    segments.append({
                        "start": seg["start"] + offset,
                        "end": seg["end"] + offset,
                        "text": seg["text"].strip(),
                    })
                texts.append(result["text"].strip())
                offset += T.probe_duration(chunk)
                update(job_id,
                       words=sum(len(t.split()) for t in texts),
                       preview=" ".join(texts)[-600:],
                       percent=10 + int(85 * (i + 1) / len(chunks)))

            os.makedirs(OUT_DIR, exist_ok=True)
            stem = os.path.splitext(os.path.basename(original_name))[0]
            safe = re.sub(r"[^\w\-.]+", "_", stem).strip("_") or "transcript"
            base = os.path.join(OUT_DIR, safe)
            written = T.write_outputs(base, stem, segments, texts, ["txt", "srt", "md"])

            update(job_id,
                   state="done", percent=100,
                   message="finished",
                   words=sum(len(t.split()) for t in texts),
                   quality=T.quality_report(segments),
                   preview=" ".join(texts)[:4000],
                   files={os.path.splitext(p)[1].lstrip("."): p for p in written})

    except Exception:
        update(job_id, state="error", percent=100,
               message="something went wrong",
               error=traceback.format_exc(limit=3))
    finally:
        shutil.rmtree(work, ignore_errors=True)
        try:
            os.remove(src_path)
        except OSError:
            pass


# --------------------------------------------------------------------------- #
# minimal multipart/form-data parsing (stdlib only)
# --------------------------------------------------------------------------- #

def parse_multipart(body, boundary):
    """Return (fields, files) where files maps name -> (filename, bytes)."""
    fields, files = {}, {}
    sep = b"--" + boundary
    for part in body.split(sep):
        if not part or part in (b"--\r\n", b"--"):
            continue
        part = part.lstrip(b"\r\n")
        if b"\r\n\r\n" not in part:
            continue
        raw_head, data = part.split(b"\r\n\r\n", 1)
        if data.endswith(b"\r\n"):
            data = data[:-2]
        head = raw_head.decode("utf-8", "replace")
        name_m = re.search(r'name="([^"]*)"', head)
        if not name_m:
            continue
        name = name_m.group(1)
        file_m = re.search(r'filename="([^"]*)"', head)
        if file_m and file_m.group(1):
            files[name] = (os.path.basename(file_m.group(1)), data)
        else:
            fields[name] = data.decode("utf-8", "replace")
    return fields, files


# --------------------------------------------------------------------------- #
# page
# --------------------------------------------------------------------------- #

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Local Transcriber</title>
<style>
  :root {
    --bg:#f6f7f9; --card:#fff; --ink:#16181d; --muted:#6b7280;
    --line:#e3e6ea; --accent:#2f6df6; --ok:#0f8a4f; --warn:#b45309; --err:#c0392b;
  }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#14161a; --card:#1c1f25; --ink:#e8eaed; --muted:#9aa2ad;
            --line:#2c313a; --accent:#5b8dff; }
  }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--ink); font:15px/1.55 -apple-system,
         BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif; }
  .wrap { max-width:760px; margin:0 auto; padding:32px 20px 64px; }
  h1 { font-size:22px; margin:0 0 4px; letter-spacing:-.01em; }
  .sub { color:var(--muted); margin:0 0 24px; font-size:14px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:12px;
          padding:20px; margin-bottom:16px; }
  #drop { border:2px dashed var(--line); border-radius:12px; padding:40px 20px;
          text-align:center; cursor:pointer; transition:.15s; }
  #drop:hover, #drop.over { border-color:var(--accent); background:rgba(47,109,246,.05); }
  #drop h2 { margin:0 0 6px; font-size:16px; font-weight:600; }
  #drop p { margin:0; color:var(--muted); font-size:13px; }
  .pick { color:var(--accent); text-decoration:underline; }
  .row { display:flex; gap:14px; flex-wrap:wrap; margin-top:16px; }
  .field { flex:1; min-width:150px; }
  label { display:block; font-size:12px; font-weight:600; color:var(--muted);
          text-transform:uppercase; letter-spacing:.04em; margin-bottom:5px; }
  select, input[type=text] { width:100%; padding:9px 10px; border:1px solid var(--line);
          border-radius:8px; background:var(--card); color:var(--ink); font-size:14px; }
  .hint { font-size:12px; color:var(--muted); margin-top:6px; }
  button { background:var(--accent); color:#fff; border:0; border-radius:8px;
           padding:11px 20px; font-size:15px; font-weight:600; cursor:pointer; }
  button:disabled { opacity:.5; cursor:default; }
  .bar { height:8px; background:var(--line); border-radius:99px; overflow:hidden; margin:14px 0 8px; }
  .bar div { height:100%; width:0; background:var(--accent); transition:width .4s; }
  .stat { display:flex; gap:20px; flex-wrap:wrap; font-size:13px; color:var(--muted); }
  .stat b { color:var(--ink); font-weight:600; }
  pre { white-space:pre-wrap; word-break:break-word; background:var(--bg);
        border:1px solid var(--line); border-radius:8px; padding:12px; font-size:13px;
        max-height:280px; overflow:auto; margin:12px 0 0;
        font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; }
  .dl { display:inline-block; margin:6px 8px 0 0; padding:9px 16px; border-radius:8px;
        border:1px solid var(--line); text-decoration:none; color:var(--ink);
        font-size:14px; font-weight:600; }
  .dl:hover { border-color:var(--accent); color:var(--accent); }
  .msg { font-size:14px; margin:0; }
  .ok { color:var(--ok); } .warn { color:var(--warn); } .err { color:var(--err); }
  .hidden { display:none !important; }
  .fname { font-weight:600; word-break:break-all; }
</style>
</head>
<body>
<div class="wrap">
  <h1>Local Transcriber</h1>
  <p class="sub">Runs on your machine. Your recording is never uploaded anywhere.</p>

  <div class="card" id="setup">
    <div id="drop">
      <h2 id="droptitle">Drop a video or audio file here</h2>
      <p id="dropsub">or <span class="pick">choose a file</span> &middot; mp4, mkv, mov, mp3, wav, m4a &hellip;</p>
      <input type="file" id="file" class="hidden"
             accept="video/*,audio/*,.mp4,.mkv,.mov,.avi,.webm,.wmv,.m4v,.mp3,.wav,.m4a,.aac,.flac,.ogg">
    </div>

    <div class="row">
      <div class="field">
        <label for="model">Quality</label>
        <select id="model">
          <option value="tiny">Fastest (tiny)</option>
          <option value="small" selected>Balanced (small)</option>
          <option value="medium">Best (medium) &mdash; slower</option>
        </select>
      </div>
      <div class="field">
        <label for="language">Language</label>
        <select id="language">
          <option value="">Detect automatically</option>
          <option value="en">English</option>
          <option value="hi">Hindi</option>
          <option value="de">German</option>
          <option value="fr">French</option>
          <option value="es">Spanish</option>
          <option value="ja">Japanese</option>
          <option value="zh">Chinese</option>
        </select>
      </div>
    </div>
    <p class="hint">Set the language explicitly for mixed-language audio &mdash; auto-detect
       is what produces garbled text.</p>

    <div class="row">
      <div class="field">
        <label for="start">Start (optional)</label>
        <input type="text" id="start" placeholder="00:05:00">
      </div>
      <div class="field">
        <label for="end">End (optional)</label>
        <input type="text" id="end" placeholder="00:20:00">
      </div>
    </div>
    <p class="hint">Leave both blank for the whole recording.</p>

    <div class="row" style="margin-top:18px">
      <button id="go" disabled>Transcribe</button>
    </div>
  </div>

  <div class="card hidden" id="progress">
    <p class="msg"><span class="fname" id="pname"></span></p>
    <div class="bar"><div id="fill"></div></div>
    <p class="msg" id="pmsg">starting&hellip;</p>
    <div class="stat" id="pstat"></div>
    <pre id="ppreview" class="hidden"></pre>
  </div>

  <div class="card hidden" id="result">
    <p class="msg" id="rmsg"></p>
    <div class="stat" id="rstat"></div>
    <div id="rdl"></div>
    <pre id="rpreview" class="hidden"></pre>
  </div>
</div>

<script>
const $ = id => document.getElementById(id);
let chosen = null, timer = null;

const drop = $('drop'), fileInput = $('file');
drop.onclick = () => fileInput.click();
drop.ondragover = e => { e.preventDefault(); drop.classList.add('over'); };
drop.ondragleave = () => drop.classList.remove('over');
drop.ondrop = e => {
  e.preventDefault(); drop.classList.remove('over');
  if (e.dataTransfer.files.length) setFile(e.dataTransfer.files[0]);
};
fileInput.onchange = () => { if (fileInput.files.length) setFile(fileInput.files[0]); };

function setFile(f) {
  chosen = f;
  $('droptitle').textContent = f.name;
  $('dropsub').textContent = (f.size / 1048576).toFixed(0) + ' MB — click to choose a different file';
  $('go').disabled = false;
}

$('go').onclick = () => {
  if (!chosen) return;
  $('go').disabled = true;
  const fd = new FormData();
  fd.append('file', chosen);
  fd.append('model', $('model').value);
  fd.append('language', $('language').value);
  fd.append('start', $('start').value.trim());
  fd.append('end', $('end').value.trim());

  $('setup').classList.add('hidden');
  $('progress').classList.remove('hidden');
  $('pname').textContent = chosen.name;
  $('pmsg').textContent = 'uploading to the local server…';

  fetch('/upload', { method:'POST', body: fd })
    .then(r => r.json())
    .then(d => { if (d.error) { fail(d.error); } else { poll(d.job); } })
    .catch(e => fail(String(e)));
};

function poll(job) {
  timer = setInterval(() => {
    fetch('/status?job=' + job).then(r => r.json()).then(d => {
      $('fill').style.width = d.percent + '%';
      $('pmsg').textContent = d.message;
      const bits = [];
      if (d.duration) bits.push('<span>length <b>' + d.duration + '</b></span>');
      if (d.chunks)   bits.push('<span>part <b>' + d.chunk + '/' + d.chunks + '</b></span>');
      if (d.words)    bits.push('<span>words so far <b>' + d.words + '</b></span>');
      if (d.level)    bits.push('<span>audio <b>' + d.level + '</b></span>');
      $('pstat').innerHTML = bits.join('');
      if (d.preview) { $('ppreview').classList.remove('hidden'); $('ppreview').textContent = d.preview; }
      if (d.state === 'done' || d.state === 'error' || d.state === 'skipped') {
        clearInterval(timer); finish(d);
      }
    }).catch(() => {});
  }, 1000);
}

function finish(d) {
  $('progress').classList.add('hidden');
  $('result').classList.remove('hidden');
  const r = $('rmsg');
  if (d.state === 'done') {
    r.className = 'msg ok';
    r.textContent = 'Transcript ready — ' + d.words + ' words.';
    const stats = [];
    if (d.duration) stats.push('<span>length <b>' + d.duration + '</b></span>');
    if (d.quality)  stats.push('<span>' + d.quality.split('\\n')[0] + '</span>');
    $('rstat').innerHTML = stats.join('');
    let links = '';
    for (const k of ['txt','srt','md']) {
      if (d.files[k]) links += '<a class="dl" href="/download?job=' + d.id +
                               '&fmt=' + k + '">Download .' + k + '</a>';
    }
    $('rdl').innerHTML = links + '<a class="dl" href="/">Transcribe another</a>';
    if (d.preview) { $('rpreview').classList.remove('hidden'); $('rpreview').textContent = d.preview; }
  } else if (d.state === 'skipped') {
    r.className = 'msg warn';
    r.textContent = d.message;
    $('rdl').innerHTML = '<a class="dl" href="/">Try another file</a>';
  } else {
    r.className = 'msg err';
    r.textContent = 'Failed: ' + (d.error || d.message);
    $('rdl').innerHTML = '<a class="dl" href="/">Try again</a>';
  }
}

function fail(msg) {
  clearInterval(timer);
  $('progress').classList.add('hidden');
  $('result').classList.remove('hidden');
  $('rmsg').className = 'msg err';
  $('rmsg').textContent = 'Failed: ' + msg;
  $('rdl').innerHTML = '<a class="dl" href="/">Try again</a>';
}
</script>
</body>
</html>
"""


# --------------------------------------------------------------------------- #
# server
# --------------------------------------------------------------------------- #

class Handler(BaseHTTPRequestHandler):
    server_version = "LocalTranscriber"

    def log_message(self, fmt, *a):  # keep the console quiet
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8", extra=None):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        q = parse_qs(url.query)

        if url.path in ("/", "/index.html"):
            return self._send(200, PAGE, "text/html; charset=utf-8")

        if url.path == "/favicon.ico":
            # tiny transparent gif, so browsers stop asking
            import base64
            gif = base64.b64decode(b"R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7")
            return self._send(200, gif, "image/gif")

        if url.path == "/status":
            job = snapshot((q.get("job") or [""])[0])
            if not job:
                return self._send(404, json.dumps({"error": "unknown job"}))
            return self._send(200, json.dumps(job))

        if url.path == "/download":
            job = snapshot((q.get("job") or [""])[0])
            fmt = (q.get("fmt") or [""])[0]
            if not job or fmt not in job.get("files", {}):
                return self._send(404, "not found", "text/plain; charset=utf-8")
            path = job["files"][fmt]
            try:
                with open(path, "rb") as f:
                    data = f.read()
            except OSError:
                return self._send(404, "file missing", "text/plain; charset=utf-8")
            name = os.path.basename(path)
            return self._send(200, data, "application/octet-stream",
                              {"Content-Disposition": f'attachment; filename="{name}"'})

        self._send(404, "not found", "text/plain; charset=utf-8")

    def do_POST(self):
        if urlparse(self.path).path != "/upload":
            return self._send(404, json.dumps({"error": "not found"}))

        ctype = self.headers.get("Content-Type", "")
        m = re.search(r"boundary=([^;]+)", ctype)
        if not m:
            return self._send(400, json.dumps({"error": "expected a multipart upload"}))
        boundary = m.group(1).strip('"').encode()

        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return self._send(400, json.dumps({"error": "empty upload"}))
        if length > MAX_UPLOAD:
            return self._send(413, json.dumps({"error": "file is larger than 16 GB"}))

        # Read the body in blocks so multi-GB videos don't stall.
        buf = bytearray()
        remaining = length
        while remaining > 0:
            block = self.rfile.read(min(1024 * 1024, remaining))
            if not block:
                break
            buf.extend(block)
            remaining -= len(block)

        fields, files = parse_multipart(bytes(buf), boundary)
        del buf
        if "file" not in files:
            return self._send(400, json.dumps({"error": "no file was received"}))

        filename, data = files["file"]
        if not data:
            return self._send(400, json.dumps({"error": "the file was empty"}))

        suffix = os.path.splitext(filename)[1] or ".bin"
        fd, tmp = tempfile.mkstemp(prefix="upload_", suffix=suffix)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        del data

        opts = {
            "model": fields.get("model", "small"),
            "language": fields.get("language", "") or None,
            "start": fields.get("start", ""),
            "end": fields.get("end", ""),
            "chunk": 10,
        }
        if opts["model"] not in ("tiny", "base", "small", "medium", "large", "turbo"):
            opts["model"] = "small"

        job_id = new_job(filename)
        threading.Thread(target=run_job, args=(job_id, tmp, filename, opts),
                         daemon=True).start()
        self._send(200, json.dumps({"job": job_id}))


def main():
    ap = argparse.ArgumentParser(description="Local Transcriber — web interface")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--out", default="transcripts", help="where transcripts are saved")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    global OUT_DIR
    OUT_DIR = os.path.abspath(args.out)
    os.makedirs(OUT_DIR, exist_ok=True)

    if not T.have("ffmpeg") or not T.have("ffprobe"):
        T.die("ffmpeg/ffprobe not found on PATH.\n"
              "  Windows : winget install Gyan.FFmpeg   (then reopen the terminal)\n"
              "  macOS   : brew install ffmpeg\n"
              "  Linux   : sudo apt install ffmpeg")
    try:
        import whisper  # noqa: F401
    except ImportError:
        T.die("the whisper package is not installed.\n  pip install -U openai-whisper")

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}"
    print(f"\n  Local Transcriber is running at  {url}")
    print(f"  Transcripts are saved to         {OUT_DIR}")
    print("\n  Press Ctrl+C to stop.\n")
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopped.")


if __name__ == "__main__":
    main()
