#!/usr/bin/env python3
"""Local server for the presentation deck: live clip picker, run stream, saved runs. Stdlib only.

    python 3_edge_demo/deck_server.py [--port 8765] [--run RUN_DIR] [--dry] [--serial S] [--adb PATH]
                                      [--clips DIR] [--out-root DIR]

Binds 127.0.0.1 only. The Windows browser reaches it at http://localhost:<port> through WSL2
localhost forwarding (present.sh opens it). Use present.sh, which also sets TZ=Asia/Kolkata.

GET  /                      the deck (deck_page.render_deck): the last run this server finished, else --run,
                            else the newest LIVE, runtime-timed run under --out-root
GET  /api/clips             clips from <clips>/clips.json whose mp4 exists, with a short credit each
GET  /clips/<poster>.jpg    a poster JPEG listed in clips.json
POST /api/run               {"clip": "<file in clips.json>"} or a multipart mp4 upload (field 'file', saved to
                            ~/rwkv-work/demo_assets/uploads/). Starts run_video_demo.sh --no-open (plus --dry-run with
                            --dry). One run at a time: 409 while one is going. Returns 202 {"job": id}.
GET  /api/stream            Server-Sent Events for the current run: stage start/done (decode, laptop, push, npu, pull,
                            results), then done {run} or error {message, tail: last 15 log lines}; each with ms since start
GET  /api/run/<id>/data     deck_data(R, thumbs) of run folder <id> (video_YYYYMMDD_HHMMSS) for applyRun
GET  /api/runs              saved LIVE runs, newest first: clip, timestamp, timing method, agree, min cosine, mean ms
GET  /api/health            {"ok": true, "dry": ..., "busy": ...}
Each run's full log is kept in <out-root>/server_logs/.
"""
import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import threading
import time
from email.parser import BytesParser
from email.policy import default as email_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
from deck_page import clip_credit, deck_data, load_clips, render_deck  # noqa: E402

RUN_ID = re.compile(r"^video_\d{8}_\d{6}$")
MAX_UPLOAD = 300_000_000
STAGES = ["decode", "laptop", "push", "npu", "pull", "results"]
STAGE_NAMES = {"decode": "decoding the clip", "laptop": "the laptop FP32 pass", "push": "the push to the phone",
               "npu": "the phone NPU call", "pull": "the pull from the phone", "results": "comparing and building the results"}


_SDK = {}


def sdk_env():
    """QAIRT SDK variables for a run subprocess (same rule as sdk_env.sh), and the timer it will get.
    The viewer must actually start with its libraries (SDK lib dir + user-local libc++), checked once."""
    if not _SDK:
        root = Path(os.environ.get("QAIRT_SDK_ROOT") or Path.home() / "qnn/qairt/2.51.0.260929")
        viewer = root / "bin" / "x86_64-linux-clang" / "qnn-profile-viewer"
        ld = f"{root}/lib/x86_64-linux-clang:{Path.home()}/.local/share/sdk-libs/root/usr/lib/x86_64-linux-gnu"
        ok = False
        if os.access(viewer, os.X_OK):
            try:
                ok = subprocess.run([str(viewer), "--help"], capture_output=True, timeout=20,
                                    env=dict(os.environ, LD_LIBRARY_PATH=ld)).returncode == 0
            except (OSError, subprocess.TimeoutExpired):
                ok = False
        _SDK["env"] = {"QAIRT_SDK_ROOT": str(root), "QNN_SDK_ROOT": os.environ.get("QNN_SDK_ROOT") or str(root)} if ok else {}
        _SDK["timer"] = "runtime" if ok else "wall"
    return _SDK["env"], _SDK["timer"]


def _adb_line(line):
    return "[adb]" in line or "[dry]" in line


# A line of run_video_demo.sh output -> the stage that starts with it (stages only move forward).
TRIGGERS = [
    (lambda l: l.startswith("[frames]"), "laptop"),
    (lambda l: l.startswith("[host]"), "push"),
    (lambda l: _adb_line(l) and ("./qnn-net-run" in l or "cd /data/local/tmp/qnn/eval &&" in l), "npu"),
    (lambda l: _adb_line(l) and " pull " in l and "/out " in l, "pull"),
    (lambda l: l.startswith("[phone] timing method"), "results"),
]


class Job:
    def __init__(self, jid, clip, subject, log_path):
        self.id, self.clip, self.subject = jid, clip, subject
        self.t0 = time.monotonic()
        self.events, self.lines = [], []
        self.cond = threading.Condition()
        self.finished, self.run_id, self.out_dir = False, None, None
        self.stage_i = -1
        self.log = open(log_path, "w", encoding="utf-8")

    def ms(self):
        return round((time.monotonic() - self.t0) * 1000)

    def emit(self, **ev):
        with self.cond:
            ev.update(job=self.id, ms=self.ms())
            self.events.append(ev)
            self.cond.notify_all()

    def advance(self, k):
        """Close every open stage before stage k and start k (idempotent, forward only)."""
        while self.stage_i < k:
            if self.stage_i >= 0:
                self.emit(type="stage", stage=STAGES[self.stage_i], state="done")
            self.stage_i += 1
            self.emit(type="stage", stage=STAGES[self.stage_i], state="start")

    def finish(self, **ev):
        if self.stage_i >= 0 and ev.get("type") == "done":
            self.emit(type="stage", stage=STAGES[self.stage_i], state="done")
        self.emit(**ev)
        with self.cond:
            self.finished = True
            self.cond.notify_all()
        self.log.close()


class Deck:
    """Server state: config, the current job, cached run data."""

    def __init__(self, a):
        self.a = a
        self.out_root = Path(a.out_root).expanduser()
        self.clips_dir = Path(a.clips).expanduser()
        self.uploads = Path("~/rwkv-work/demo_assets/uploads").expanduser()
        self.lock = threading.Lock()
        self.job = None
        self.jobs = 0
        self.last_run = None
        self.cache = {}
        self.start_run = Path(a.run).expanduser() if a.run else self.default_run()
        if not self.start_run or not (self.start_run / "results.json").exists():
            raise SystemExit(f"no run to show: give --run DIR (looked under {self.out_root})")

    # ---- runs
    def run_dirs(self):
        return sorted((d for d in self.out_root.glob("video_*") if RUN_ID.match(d.name) and (d / "results.json").exists()),
                      key=lambda d: d.name, reverse=True)

    def summary(self, d):
        key = (d.name, (d / "results.json").stat().st_mtime)
        if key not in self.cache:
            R = json.loads((d / "results.json").read_text())
            S, run = R["summary"], R["run"]
            self.cache[key] = {"id": d.name, "mode": run.get("mode"), "clip_name": run.get("clip_name"),
                               "timestamp": run.get("timestamp"), "tz": run.get("tz"), "method": R["latency"].get("method"),
                               "agree": S["agree"], "n": S["n"], "cos_min": S["cos_min"], "npu_mean_ms": S["npu_mean_ms"]}
        return self.cache[key]

    def default_run(self):
        for d in self.run_dirs():
            s = self.summary(d)
            if s["mode"] == "live" and s["method"] == "runtime":
                return d
        dirs = self.run_dirs()
        return dirs[0] if dirs else None

    def load(self, d):
        R = json.loads((d / "results.json").read_text())
        thumbs = [(d / "thumbs" / f"frame_{i:03d}.jpg").read_bytes() for i in range(R["summary"]["n"])]
        return R, thumbs

    def page(self):
        d = self.last_run or self.start_run
        R, thumbs = self.load(d)
        return render_deck(R, thumbs, clips=load_clips(self.clips_dir / "clips.json"))

    def run_data(self, rid):
        if not RUN_ID.match(rid):
            return None
        d = self.out_root / rid
        if not (d / "results.json").exists():
            return None
        R, thumbs = self.load(d)
        return deck_data(R, thumbs)

    # ---- clips
    def clips(self):
        man = load_clips(self.clips_dir / "clips.json") or {"clips": []}
        out = []
        for c in man.get("clips", []):
            if not (self.clips_dir / c["file"]).exists():
                continue
            short, _ = clip_credit(c)
            out.append({"file": c["file"], "poster": c.get("poster"), "subject": c.get("subject", c["file"]),
                        "title": c.get("title"), "credit": short,
                        "duration_s": c.get("duration_s"), "labels": c.get("laptop_labels"), "edited": c.get("edited", False)})
        return out

    # ---- jobs
    def busy(self):
        return self.job is not None and not self.job.finished

    def start(self, clip_path, subject):
        with self.lock:
            if self.busy():
                return None
            self.jobs += 1
            logs = self.out_root / "server_logs"
            logs.mkdir(parents=True, exist_ok=True)
            jid = f"job{self.jobs}_{datetime.datetime.now():%H%M%S}"
            job = Job(jid, str(clip_path), subject, logs / f"{jid}.log")
            self.job = job
        threading.Thread(target=self._run, args=(job,), daemon=True).start()
        return job

    def _run(self, job):
        a = self.a
        env = dict(os.environ, TZ=os.environ.get("TZ", "Asia/Kolkata"), PYTHONUNBUFFERED="1", NO_OPEN="1",
                   CLIP=job.clip, PY=a.py, OUT_ROOT=str(self.out_root), **sdk_env()[0])
        if a.serial:
            env["ADB_SERIAL"] = a.serial
        if a.adb:
            env["ADB"] = a.adb
        cmd = ["bash", str(HERE / "run_video_demo.sh"), "--no-open"] + (["--dry-run"] if a.dry else [])
        job.advance(0)
        done_seen = False
        try:
            p = subprocess.Popen(cmd, cwd=str(REPO), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, bufsize=1, errors="replace")
            for raw in p.stdout:
                line = raw.rstrip("\n")
                job.lines.append(line)
                job.log.write(line + "\n")
                job.log.flush()
                s = line.strip()
                m = re.search(r"-> (\S+)$", s) if s.startswith("=== video demo:") else None
                if m:
                    job.out_dir = Path(m.group(1))
                for pred, stage in TRIGGERS:
                    if pred(s):
                        job.advance(STAGES.index(stage))
                if s.startswith("=== done"):
                    done_seen = True
            rc = p.wait(timeout=60)
        except Exception as e:  # noqa: BLE001
            rc = -1
            job.lines.append(f"[server] {type(e).__name__}: {e}")
        run_ok = done_seen and rc == 0 and job.out_dir is not None and (job.out_dir / "results.json").exists()
        if run_ok:
            job.run_id = job.out_dir.name
            self.last_run = job.out_dir
            job.finish(type="done", run=job.run_id)
        else:
            stop = [l for l in job.lines if re.search(r"STOP|Error|error:|Traceback|not found|unauthorized", l)]
            where = STAGE_NAMES.get(STAGES[max(job.stage_i, 0)], "the run")
            msg = f"The run stopped during {where} (exit code {rc})." + (f" {stop[-1].strip()[:240]}" if stop else "")
            keep = [l if len(l) <= 160 else l[:157] + "..." for l in job.lines
                    if not re.match(r"\s*(configuration:|built with|lib\w+\s+\d)", l)]  # drop ffmpeg's build banner
            job.finish(type="error", message=msg, rc=rc, tail=keep[-15:])


def make_handler(deck):
    class H(BaseHTTPRequestHandler):
        server_version = "deck_server/1"

        def log_message(self, fmt, *args):  # quiet: only runs and failures
            if self.command == "POST" or (len(args) > 1 and str(args[1])[:1] in "45"):
                sys.stderr.write("[http] " + (fmt % args) + "\n")

        def _send(self, code, body, ctype="application/json; charset=utf-8"):
            if isinstance(body, (dict, list)):
                body = json.dumps(body)
            if isinstance(body, str):
                body = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = unquote(urlparse(self.path).path)
            try:
                if path in ("/", "/index.html", "/deck.html"):
                    return self._send(200, deck.page(), "text/html; charset=utf-8")
                if path == "/api/health":
                    return self._send(200, {"ok": True, "dry": deck.a.dry, "busy": deck.busy(), "timer": sdk_env()[1]})
                if path == "/api/clips":
                    return self._send(200, {"dry": deck.a.dry, "timer": sdk_env()[1], "clips": deck.clips()})
                if path.startswith("/clips/"):
                    name = path[len("/clips/"):]
                    posters = {c["poster"] for c in deck.clips() if c.get("poster")}
                    if name in posters and re.match(r"^[\w.-]+\.jpg$", name):
                        return self._send(200, (deck.clips_dir / name).read_bytes(), "image/jpeg")
                    return self._send(404, {"error": "no such poster"})
                if path == "/api/runs":
                    titles = {c["file"]: c.get("title") or c["subject"] for c in deck.clips()}
                    runs = [dict(s, title=titles.get(s["clip_name"]))
                            for s in (deck.summary(d) for d in deck.run_dirs()) if s["mode"] == "live"]
                    return self._send(200, {"runs": runs})
                m = re.match(r"^/api/run/([^/]+)/data$", path)
                if m:
                    data = deck.run_data(m.group(1))
                    return self._send(200, data) if data else self._send(404, {"error": "no such run"})
                if path == "/api/stream":
                    return self.stream()
                return self._send(404, {"error": "not found"})
            except (BrokenPipeError, ConnectionResetError):
                return None

        def stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            job = deck.job
            if job is None:
                self.wfile.write(b": no run\n\n")
                return
            sent = 0
            try:
                while True:
                    with job.cond:
                        if sent >= len(job.events) and not job.finished:
                            job.cond.wait(timeout=10)
                        batch, fin = job.events[sent:], job.finished
                    if not batch and not fin:
                        self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                        continue
                    for ev in batch:
                        self.wfile.write(("data: " + json.dumps(dict(ev, now=job.ms())) + "\n\n").encode())
                    self.wfile.flush()
                    sent += len(batch)
                    if fin and sent >= len(job.events):
                        return
            except (BrokenPipeError, ConnectionResetError):
                return

        def do_POST(self):
            path = urlparse(self.path).path
            if path != "/api/run":
                return self._send(404, {"error": "not found"})
            if deck.busy():
                return self._send(409, {"error": "a run is already going", "job": deck.job.id})
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_UPLOAD:
                return self._send(413, {"error": f"upload over {MAX_UPLOAD // 1_000_000} MB"})
            body = self.rfile.read(n)
            ctype = self.headers.get("Content-Type", "")
            if ctype.startswith("multipart/form-data"):
                msg = BytesParser(policy=email_policy).parsebytes(
                    b"Content-Type: " + ctype.encode() + b"\r\nMIME-Version: 1.0\r\n\r\n" + body)
                part = next((p for p in msg.iter_parts() if p.get_filename()), None) if msg.is_multipart() else None
                if part is None:
                    return self._send(400, {"error": "no file in the upload"})
                data, fname = part.get_payload(decode=True) or b"", part.get_filename()
                if len(data) < 12 or data[4:8] != b"ftyp":
                    return self._send(400, {"error": f"{fname} is not an mp4 file"})
                deck.uploads.mkdir(parents=True, exist_ok=True)
                safe = re.sub(r"[^\w.-]", "_", Path(fname).stem)[:40] or "upload"
                dst = deck.uploads / f"{datetime.datetime.now():%Y%m%d_%H%M%S}_{safe}.mp4"
                dst.write_bytes(data)
                clip, subject = dst, fname
            else:
                try:
                    req = json.loads(body or b"{}")
                except ValueError:
                    return self._send(400, {"error": "body is not JSON"})
                names = {c["file"]: c for c in deck.clips()}
                c = names.get(str(req.get("clip", "")))
                if c is None:
                    return self._send(400, {"error": f"unknown clip {req.get('clip')!r}; choose one of {sorted(names)}"})
                clip, subject = deck.clips_dir / c["file"], c.get("title") or c["subject"]
            job = deck.start(clip, subject)
            if job is None:
                return self._send(409, {"error": "a run is already going", "job": deck.job.id})
            return self._send(202, {"job": job.id, "clip": str(clip), "dry": deck.a.dry})

    return H


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--run", default=None, help="run folder the deck starts with")
    ap.add_argument("--dry", action="store_true", help="every run is a dry run (rehearsal without the phone)")
    ap.add_argument("--serial", default=os.environ.get("ADB_SERIAL"))
    ap.add_argument("--adb", default=os.environ.get("ADB"))
    ap.add_argument("--py", default=os.environ.get("PY", sys.executable))
    ap.add_argument("--clips", default="/mnt/c/rwkv-demo-clips")
    ap.add_argument("--out-root", default="~/rwkv-work/demo_out")
    a = ap.parse_args(argv)
    os.environ.setdefault("TZ", "Asia/Kolkata")
    time.tzset()
    deck = Deck(a)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(deck))
    srv.daemon_threads = True
    print(f"[deck_server] http://localhost:{a.port}/  ({'DRY RUNS' if a.dry else 'LIVE runs'}; deck starts with "
          f"{deck.start_run.name}; clips {deck.clips_dir}; TZ {os.environ['TZ']})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
