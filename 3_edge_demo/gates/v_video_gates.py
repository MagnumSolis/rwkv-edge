#!/usr/bin/env python3
"""Offline gates for the video demo (no phone, no adb device calls, no SDK).

    python 3_edge_demo/gates/v_video_gates.py v1|v2|v3|v4|v5|all [--keep]

V1  make_test_clip.py: 60 frames, 256x256x3, 30 fps; two runs give identical frames; consecutive
    frames differ; the PNG-only path works with imageio blocked (amendment A3).
V2  preprocessing parity: video_demo's tensors equal build_real_frames.preprocess called directly
    (bit-exact), for 3 mp4 frames and 3 JPG frames.
V3  distinct input list + raws (sizes, NHWC per manifest, rejections), the existing validate_list
    still rejects distinct lines, pick_serial, parse_remote_check (amendment A4), and the image
    demo files are unchanged.
V4  latency parser on the Nov 14 fixture CSV: 50 values, first 29.08 ms, mean equal to
    latency_stats.py's own stats(); fallback label when no viewer / wrong row count.
V5  run_video_demo.sh --dry-run end to end, a --frames-dir dry run, then --from-run rebuild.
Scratch output goes to ~/rwkv-work/demo_out/gates_video_<ts>/ (outside the repo).
Each gate prints PASS/FAIL with numbers; exit 1 if any gate fails.
"""
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEMO = HERE.parent
REPO = DEMO.parent
for p in (DEMO, DEMO / "common", DEMO / "engines", REPO / "scripts", REPO / "2_qnn_hardware_deployment"):
    sys.path.insert(0, str(p))
PY = sys.executable
SCRATCH = Path("~/rwkv-work/demo_out").expanduser() / f"gates_video_{datetime.datetime.now():%Y%m%d_%H%M%S}"
FIXTURE = Path("~/rwkv-work/demo_assets/release/eval_runs/eval_run_20261114_015513").expanduser()
RESULTS = {}


def check(gate, name, ok, detail=""):
    RESULTS.setdefault(gate, []).append((name, bool(ok), detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{': ' + detail if detail else ''}", flush=True)
    return ok


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def sha_arr(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


# ------------------------------------------------------------------ V1
def v1():
    print("V1 test clip")
    import imageio.v2 as imageio
    shas, mp4s = [], []
    for k in ("a", "b"):
        out = SCRATCH / f"v1_{k}" / "clip.mp4"
        r = run([PY, str(DEMO / "make_test_clip.py"), "--out", str(out)])
        if not check("V1", f"make_test_clip run {k} exit 0", r.returncode == 0, (r.stdout + r.stderr).strip()[-300:]):
            return
        rd = imageio.get_reader(str(out), format="FFMPEG")
        meta = rd.get_meta_data()
        frames = [np.asarray(f) for f in rd]
        rd.close()
        shas.append([sha_arr(f) for f in frames])
        mp4s.append(hashlib.sha256(out.read_bytes()).hexdigest())
        check("V1", f"run {k}: 60 frames of 256x256x3 at 30 fps",
              len(frames) == 60 and all(f.shape == (256, 256, 3) for f in frames) and round(meta["fps"]) == 30,
              f"{len(frames)} frames, shape {frames[0].shape}, fps {meta['fps']}, duration {meta.get('duration')} s, "
              f"{out.stat().st_size:,} B")
    check("V1", "decoded frames identical across the two runs", shas[0] == shas[1],
          f"{sum(x == y for x, y in zip(*shas))}/60 frame hashes equal")
    print(f"  [info] mp4 bytes identical across runs: {mp4s[0] == mp4s[1]} (sha {mp4s[0][:16]} / {mp4s[1][:16]})")
    diff = sum(shas[0][i] != shas[0][i + 1] for i in range(59))
    check("V1", "consecutive decoded frames differ", diff == 59, f"{diff}/59 pairs differ")
    side = json.loads((SCRATCH / "v1_a" / "clip.json").read_text())

    # A3: PNG-only path with imageio blocked
    png = SCRATCH / "v1_png_blocked"
    stub = ("import sys; sys.modules['imageio'] = None; sys.modules['imageio.v2'] = None; "
            "sys.modules['imageio_ffmpeg'] = None; sys.path.insert(0, sys.argv[1]); "
            "import make_test_clip as m; sys.exit(m.main(sys.argv[2:]))")
    r = run([PY, "-c", stub, str(DEMO), "--png-dir", str(png), "--no-mp4"])
    from PIL import Image
    pngs = sorted(png.glob("frame_*.png"))
    same = [sha_arr(np.asarray(Image.open(p).convert("RGB"))) for p in pngs] == side["frame_sha256"]
    check("V1", "A3: --png-dir --no-mp4 works with imageio blocked", r.returncode == 0 and len(pngs) == 60 and same,
          f"exit {r.returncode}, {len(pngs)} PNGs, pixels equal to the mp4 run's source frames: {same}")
    r = run([PY, "-c", stub, str(DEMO), "--out", str(SCRATCH / "v1_blocked.mp4")])
    check("V1", "A3 control: mp4 request with imageio blocked fails cleanly",
          r.returncode == 1 and "pip install imageio" in r.stdout, r.stdout.strip()[-160:])


# ------------------------------------------------------------------ V2
def v2():
    print("V2 preprocessing parity")
    import io
    from PIL import Image
    from build_real_frames import preprocess
    import video_demo as V
    clip = SCRATCH / "v1_a" / "clip.mp4"
    if not clip.exists():
        r = run([PY, str(DEMO / "make_test_clip.py"), "--out", str(clip)])
        assert r.returncode == 0, r.stdout + r.stderr
    frames, idx = V.read_clip(clip, 3, first=False)
    for i, f in zip(idx, frames):
        a = V.preprocess_frame(f)
        buf = io.BytesIO(); f.save(buf, format="PNG")
        b = preprocess(buf.getvalue())
        check("V2", f"mp4 frame {i}: video_demo tensor == preprocess(PNG bytes)",
              a.shape == (1, 3, 224, 224) and a.dtype == np.float32 and a.tobytes() == b.tobytes(),
              f"shape {a.shape} {a.dtype}, max abs diff {float(np.abs(a - b).max())}")
    jdir = SCRATCH / "v2_jpg"
    jdir.mkdir(parents=True, exist_ok=True)
    for i, f in zip(idx, frames):
        f.save(jdir / f"frame_{i:03d}.jpg", format="JPEG", quality=90)
    jframes, jidx = V.read_frames_dir(jdir, 3, first=False)
    for i, f, p in zip(jidx, jframes, sorted(jdir.glob("*.jpg"))):
        a = V.preprocess_frame(f)
        b = preprocess(p.read_bytes())
        check("V2", f"jpg frame {p.name}: video_demo tensor == preprocess(JPEG file bytes)",
              a.tobytes() == b.tobytes(), f"max abs diff {float(np.abs(a - b).max())}")


# ------------------------------------------------------------------ V3
def v3():
    print("V3 distinct input list, raws, serial, remote check, image demo untouched")
    from phone_engine import PhoneEngine, PhoneError, load_manifest
    import video_phone as VP
    man = load_manifest()
    asset = dict(man["assets"]["vrwkv_qnn"])
    n = 6
    rng = np.random.default_rng(1)
    xs = rng.standard_normal((n, 1, 3, 224, 224)).astype(np.float32)
    vp = VP.VideoPhone(dry_run=True, stage=SCRATCH / "v3" / "phone", log=lambda s: None)
    names = vp.write_inputs(xs, asset)
    dev = "/data/local/tmp/qnn/edge_demo/video_TEST"
    lst = vp.write_distinct_list(names, f"{dev}/inputs", asset)
    lines = lst.read_text().splitlines()
    body = lines[1:]
    sizes = {(vp.inputs_dir / nm).stat().st_size for nm in names}
    check("V3", "list: header + N lines, N distinct absolute paths",
          lines[0] == "# input" and len(body) == n and len(set(body)) == n and all(b.startswith(dev) for b in body),
          f"{len(body)} lines, {len(set(body))} distinct, header '{lines[0]}'")
    check("V3", "raws: each exactly the manifest input bytes", sizes == {asset["input"]["bytes"]},
          f"sizes {sorted(sizes)} vs manifest {asset['input']['bytes']}")
    raw0 = np.fromfile(vp.inputs_dir / names[0], dtype=np.float32)
    check("V3", "raws: NHWC as the manifest requires",
          asset["input"]["layout"] == "NHWC" and np.array_equal(raw0, xs[0].transpose(0, 2, 3, 1).ravel()),
          f"layout {asset['input']['layout']}, frame 0 == x.transpose(0,2,3,1)")

    def rejects(text, label, nn=n):
        bad = SCRATCH / "v3" / "bad_list.txt"
        bad.write_text(text)
        try:
            VP.validate_distinct_list(bad, asset, nn, f"{dev}/inputs", vp.inputs_dir)
            return check("V3", f"new validator rejects {label}", False, "accepted")
        except PhoneError as e:
            return check("V3", f"new validator rejects {label}", True, str(e)[:110])

    good = lst.read_text()
    rejects(good.replace(body[1], body[0]), "a duplicate line")
    rejects("\n".join(body) + "\n", "a missing header")
    rejects(good.replace(body[2], "inputs/" + Path(body[2]).name), "a relative path")
    rejects(good, "a wrong count", nn=n + 1)
    (vp.inputs_dir / names[3]).write_bytes(b"\0" * 100)
    rejects(good, "a raw of the wrong size")
    vp.write_inputs(xs, asset)
    try:
        VP.validate_distinct_list(lst, asset, n, f"{dev}/inputs", vp.inputs_dir)
        check("V3", "new validator accepts the good list", True)
    except PhoneError as e:
        check("V3", "new validator accepts the good list", False, str(e))
    try:
        PhoneEngine.validate_list(lst, {"route": "qnn", "input": {"name": "input"}}, n, body[0])
        check("V3", "existing PhoneEngine.validate_list still rejects distinct lines", False, "accepted")
    except PhoneError as e:
        check("V3", "existing PhoneEngine.validate_list still rejects distinct lines", True, str(e)[:110])

    one = "List of devices attached\nABC123         device usb:1-1 product:x model:CPH2767 device:y\n\n"
    two = one + "XYZ789         device usb:1-2 product:x model:Pixel device:z\n"
    ok1 = VP.pick_serial(one, None) == "ABC123" and VP.pick_serial(two, "XYZ789") == "XYZ789"
    try:
        VP.pick_serial(two, None)
        ok2, msg = False, "accepted"
    except PhoneError as e:
        ok2, msg = "more than one" in str(e), str(e)[:110]
    try:
        VP.pick_serial("List of devices attached\n\n", None)
        ok3 = False
    except PhoneError:
        ok3 = True
    check("V3", "pick_serial: 1 device / explicit serial accepted", ok1)
    check("V3", "pick_serial: 2 devices without --serial refused", ok2, msg)
    check("V3", "pick_serial: 0 devices refused", ok3)

    b, s = asset["bytes"], asset["sha256"]
    cases = {"match": (f"{b}\n{s}  /data/x.bin\n", "match"),
             "size mismatch": (f"{b - 1}\n{s}  /data/x.bin\n", "mismatch"),
             "sha mismatch": (f"{b}\n{'0' * 64}  /data/x.bin\n", "mismatch"),
             "MISSING": ("MISSING\n", "missing"),
             "stat not found": ("/system/bin/sh: stat: not found\n", "unavailable"),
             "garbage": ("??? \x00 weird\n", "unavailable")}
    for label, (text, want) in cases.items():
        got = VP.parse_remote_check(text, b, s)
        check("V3", f"A4 parse_remote_check({label}) == {want}", got == want, f"got {got}")
    # A4 branch: remote check unavailable -> log + push, no STOP (fake adb, dry engine with canned output)
    logs = []
    fake = VP.VideoPhone(dry_run=True, stage=SCRATCH / "v3" / "fake", log=logs.append, serial="FAKE")
    fake.canned = {"remote check": "/system/bin/sh: sha256sum: not found\n"}
    pushed = fake.ensure_binary(asset | {"local": str(Path(man["local_root"]) / asset["file"])})
    check("V3", "A4 ensure_binary: unavailable check -> logs and pushes, no STOP",
          pushed and any("remote check unavailable, pushing binary" in x for x in logs)
          and any(c["what"] == "push binary" for c in fake.commands),
          f"pushed={pushed}; log: {[x for x in logs if 'remote' in x][:1]}")
    fake2 = VP.VideoPhone(dry_run=True, stage=SCRATCH / "v3" / "fake2", log=lambda s: None, serial="FAKE")
    fake2.canned = {"remote check": f"{b}\n{s}  /data/x.bin\n"}
    pushed2 = fake2.ensure_binary(asset | {"local": str(Path(man["local_root"]) / asset["file"])})
    check("V3", "A4 ensure_binary: matching copy -> no push", not pushed2 and
          not any(c["what"] == "push binary" for c in fake2.commands))

    # A6: post-push check of R/inputs (fake adb outputs)
    tree = ("/data/local/tmp/qnn/edge_demo/video_TS:\ninputs\n\n/data/local/tmp/qnn/edge_demo/video_TS/inputs:\n"
            "inputs\n\n/data/local/tmp/qnn/edge_demo/video_TS/inputs/inputs:\nframe_000.raw\nlist.txt\n")
    a6 = {"good (list + 60 raws)": ("LIST_OK\n60\n", True, None),
          "nested one level deeper": ("LIST_MISSING\n0\n", False, "list.txt missing"),
          "count mismatch (59 of 60)": ("LIST_OK\n59\n", False, "59 frame_*.raw files on the phone, expected 60")}
    for label, (text, want_ok, want_msg) in a6.items():
        logs6 = []
        f6 = VP.VideoPhone(dry_run=True, stage=SCRATCH / "v3" / "a6", log=logs6.append, serial="FAKE", tag="TS")
        f6.canned = {"verify pushed inputs": text, "show phone run dir": tree}
        try:
            f6.verify_pushed_inputs(60)
            ok, msg = want_ok, "accepted"
        except PhoneError as e:
            msg = str(e)
            ok = (not want_ok) and want_msg in msg and "Under /data/local/tmp/qnn/edge_demo/video_TS the phone has" in msg \
                and "inputs/inputs" in msg and any(c["what"] == "show phone run dir" for c in f6.commands)
        check("V3", f"A6 verify_pushed_inputs: {label} -> {'accepted' if want_ok else 'STOP with ls -R listing'}", ok,
              msg.splitlines()[0][:110])
    cmd6 = [c for c in f6.commands if c["what"] == "verify pushed inputs"][0]
    check("V3", "A6 check command: -s SERIAL, timeout 30 s, list.txt + frame count",
          "-s FAKE" in cmd6["cmd"] and cmd6["timeout_s"] == 30 and "list.txt" in cmd6["cmd"] and "grep -c" in cmd6["cmd"],
          cmd6["cmd"][:120])

    d = run(["git", "-C", str(REPO), "diff", "--stat", "demo/edge-showcase", "--", "3_edge_demo/engines/phone_engine.py",
             "3_edge_demo/demo.py", "3_edge_demo/run_phone_demo.sh", "3_edge_demo/common", "3_edge_demo/engines/host_engine.py",
             "scripts/latency_stats.py", "scripts/eval_outputs.py", "3_edge_demo/assets/manifest.json"])
    check("V3", "image demo files, shared helpers and manifest unchanged vs demo/edge-showcase",
          d.returncode == 0 and d.stdout.strip() == "", d.stdout.strip() or "git diff empty")


# ------------------------------------------------------------------ V4
def v4():
    print("V4 latency parser on the Nov 14 fixture")
    import latency_stats as L
    import video_phone as VP
    ms, src = L.qnn(FIXTURE, "fp16_qnn")
    own = L.stats(ms)
    t = VP.fixture_times(FIXTURE / "fp16_qnn_profile.csv", 50)
    check("V4", "50 per-frame values", len(ms) == 50 and len(t["ms"]) == 50, f"{len(ms)} rows from {src}")
    check("V4", "first value about 29.08 ms", abs(ms[0] - 29.08) < 0.005, f"{ms[0]:.3f} ms")
    check("V4", "mean equals latency_stats.py's own stats()", abs(np.mean(t["ms"]) - own["mean"]) < 1e-9,
          f"{np.mean(t['ms']):.4f} vs {own['mean']:.4f} ms")
    t60 = VP.fixture_times(FIXTURE / "fp16_qnn_profile.csv", 60)
    check("V4", "A1: N=60 cycles the 50 rows in order and says so",
          t60["ms"][50:] == ms[:10] and t60["ms"][:50] == ms and "cycled" in t60["source"], t60["source"])
    r = VP.npu_times(SCRATCH / "v4_empty", 60, call_ms=1800.0, viewer=None)
    check("V4", "no viewer -> wall-clock fallback with the label",
          r["method"] == "wall" and r["label"] == VP.WALL_LABEL and r["ms"] == [30.0] * 60, r["label"])
    d = SCRATCH / "v4_wrong_rows"
    d.mkdir(parents=True, exist_ok=True)
    (d / "fp16_qnn_profile.csv").write_text((FIXTURE / "fp16_qnn_profile.csv").read_text())
    r = VP.npu_times(d, 60, call_ms=1800.0, viewer=None)
    check("V4", "rows != N -> wall-clock fallback, never mixed", r["method"] == "wall" and "50 rows" in r["note"],
          r["note"])
    r = VP.npu_times(d, 50, call_ms=1800.0, viewer=None)
    check("V4", "rows == N -> runtime timer", r["method"] == "runtime" and r["ms"] == ms, r["label"])


# ------------------------------------------------------------------ V5
def v5():
    print("V5 video dry run end to end, frames-dir dry run, --from-run rebuild")
    env = dict(os.environ, PY=PY, OUT_ROOT=str(SCRATCH / "v5"))
    r = run(["bash", str(DEMO / "run_video_demo.sh"), "--dry-run"], env=env, cwd=str(REPO))
    (SCRATCH / "v5_stdout.txt").write_text(r.stdout + r.stderr)
    if not check("V5", "run_video_demo.sh --dry-run exit 0", r.returncode == 0, (r.stdout + r.stderr).strip()[-400:]):
        return
    m = re.search(r"\[page\] (\S+index\.html)", r.stdout)
    page = Path(m.group(1))
    out = page.parent
    _check_page("default clip", page, out, r.stdout, n_expect=60)
    # frames-dir path
    fdir = SCRATCH / "v5_frames"
    run([PY, str(DEMO / "make_test_clip.py"), "--png-dir", str(fdir), "--no-mp4", "--n", "60"])
    r2 = run([PY, str(DEMO / "video_demo.py"), "--frames-dir", str(fdir), "--n-frames", "30", "--dry-run",
              "--out", str(SCRATCH / "v5_framesdir")], cwd=str(REPO))
    ok = r2.returncode == 0
    check("V5", "--frames-dir dry run (30 frames) exit 0", ok, (r2.stdout + r2.stderr).strip()[-300:])
    if ok:
        _check_page("frames-dir", SCRATCH / "v5_framesdir" / "index.html", SCRATCH / "v5_framesdir", r2.stdout,
                    n_expect=30)
    # rebuild
    r3 = run([PY, str(DEMO / "video_demo.py"), "--from-run", str(out)], cwd=str(REPO))
    m3 = re.search(r"\[page\] (\S+index\.html)", r3.stdout)
    if not check("V5", "--from-run exit 0", r3.returncode == 0 and m3, (r3.stdout + r3.stderr).strip()[-300:]):
        return
    p2 = Path(m3.group(1))
    a, b = page.read_text().splitlines(), p2.read_text().splitlines()
    diff = [(x, y) for x, y in zip(a, b) if x != y]
    check("V5", "rebuilt page differs only in the badge line",
          len(a) == len(b) and len(diff) == 1 and "REBUILT FROM" in diff[0][1],
          f"{len(a)} vs {len(b)} lines, {len(diff)} differing; {diff[0][1][:120] if diff else ''}")
    ra = json.loads((out / "results.json").read_text())
    rb = json.loads((p2.parent / "results.json").read_text())
    check("V5", "rebuilt results.json: identical metrics and per-frame values",
          ra["summary"] == rb["summary"] and ra["frames"] == rb["frames"], "summary + frames equal")


def _check_page(tag, page, out, stdout, n_expect):
    html = page.read_text()
    R = json.loads((out / "results.json").read_text())
    S = R["summary"]
    size = page.stat().st_size
    check("V5", f"[{tag}] page < 3 MB", size < 3_000_000, f"{size:,} B")
    ext = re.findall(r"""(?:src|href)\s*=\s*["']?(https?:)""", html) + re.findall(r"<script[^>]+src", html)
    check("V5", f"[{tag}] offline: no external src/href, no <script src>", not ext, f"{len(ext)} external refs")
    n_sec = html.count("<section")
    n_ban = html.count("class='drybanner'")
    check("V5", f"[{tag}] DRY RUN banner on every section", n_sec > 0 and n_ban == n_sec + 1,
          f"{n_sec} sections, {n_ban} banners (sections + header)")
    check("V5", f"[{tag}] both SVG charts present", "id='chart-cos'" in html and "id='chart-ms'" in html)
    check("V5", f"[{tag}] A1 cycled-fixture note on page and in results.json",
          (n_expect <= 50) or ("simulated from 50-frame fixture, cycled" in html
                               and "cycled" in R["latency"]["source"]), R["latency"]["source"])
    check("V5", f"[{tag}] A2 warm-up frame marked and excluded",
          "warm-up" in html and R["latency"]["warmup_ms"] == R["frames"][0]["npu_ms"]
          and S["npu_n"] == n_expect - 1, f"warmup_ms {R['latency']['warmup_ms']}, stats over {S['npu_n']} frames")
    shown = {"agreement": f"{S['agree']}/{S['n']}", "cos_min": f"{S['cos_min']:.6f}",
             "npu_mean": f"{S['npu_mean_ms']:.2f}", "npu_p95": f"{S['npu_p95_ms']:.2f}", "fps": f"{S['eff_fps']:.1f}",
             "budget": f"{S['within_budget']}/{S['npu_n']}"}
    missing = [k for k, v in shown.items() if v not in html]
    check("V5", f"[{tag}] page numbers match results.json", not missing, f"missing on page: {missing}" if missing else
          ", ".join(f"{k}={v}" for k, v in shown.items()))
    check("V5", f"[{tag}] simulation: agreement N/N and min cosine > 0.9999",
          S["agree"] == S["n"] == n_expect and S["cos_min"] > 0.9999, f"{S['agree']}/{S['n']}, min cos {S['cos_min']:.7f}")
    tops = {}
    for f in R["frames"]:
        tops[f["host_label"]] = tops.get(f["host_label"], 0) + 1
    print(f"  [info] [{tag}] host top-1 classes: {tops}; host label changes {S['host_changes']}, phone {S['phone_changes']}")
    cmds = [ln for ln in stdout.splitlines() if "[dry] adb" in ln]
    no_s = [c for c in cmds if "-s <SERIAL>" not in c and "devices" not in c]
    tmo = [int(t) for t in re.findall(r"timeout (\d+) s", "\n".join(cmds))]
    # count only the runner invocation, not the doctor's `ls .../qnn-net-run` file check
    runs = [c for c in cmds if "./qnn-net-run --backend" in c]
    check("V5", f"[{tag}] printed adb commands: -s <SERIAL>, timeouts <= 180 s, exactly one qnn-net-run invocation",
          cmds and not no_s and tmo and max(tmo) <= 180 and len(runs) == 1,
          f"{len(cmds)} commands, max timeout {max(tmo) if tmo else None} s, {len(runs)} runner invocation(s), "
          f"{len(no_s)} without -s")
    # the live sequence (plan table + A6), in order
    expect = ["list devices", "soc model", "runtime files", "remote check", "push binary (only if needed)", "push inputs",
              "verify pushed inputs", "qnn-net-run over", "pull outputs", "pull run.log", "remove this run's phone dir"]
    whats = [c["what"] for c in R["adb_commands"]]
    order_ok = len(whats) == len(expect) and all(w.startswith(e) for w, e in zip(whats, expect))
    verify = [c for c in R["adb_commands"] if c["what"] == "verify pushed inputs"]
    check("V5", f"[{tag}] adb sequence matches the table incl. the A6 check right after the input push",
          order_ok and verify and verify[0]["timeout_s"] == 30, f"{len(whats)} commands: {' | '.join(w[:22] for w in whats)}")


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    SCRATCH.mkdir(parents=True, exist_ok=True)
    print(f"scratch: {SCRATCH}")
    gates = {"v1": v1, "v2": v2, "v3": v3, "v4": v4, "v5": v5}
    for k in (gates if which == "all" else [which]):
        gates[k]()
    bad = {g: [n for n, ok, _ in rows if not ok] for g, rows in RESULTS.items()}
    for g, rows in RESULTS.items():
        print(f"{g}: {'PASS' if not bad[g] else 'FAIL'} ({sum(ok for _, ok, _ in rows)}/{len(rows)} checks)")
    (SCRATCH / "gates.json").write_text(json.dumps(RESULTS, indent=2))
    return 1 if any(bad.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
