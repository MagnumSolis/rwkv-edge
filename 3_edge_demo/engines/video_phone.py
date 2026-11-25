"""Video phone engine: N distinct frames through the OnePlus 15R NPU in ONE qnn-net-run call.

Separate from phone_engine.PhoneEngine on purpose (that class serves the image demo and stays
unchanged). Differences:
- every adb call carries `-s SERIAL` and a short timeout (30 / 60 / 180 s, never 600 s);
  the only call without -s is `adb devices -l`, which is how the serial is chosen;
- the input list holds N DISTINCT raw files (precedent: scripts/demo_device.sh, 50 frames,
  Nov 14), validated by validate_distinct_list (the image demo's validate_list is untouched);
- inputs go to the phone as ONE directory push, followed by one check that list.txt and N raws
  landed in <run dir>/inputs (else STOP showing what is there); outputs come back as ONE pull;
- the context binary is pushed only if the phone copy's size + sha256 differ (or cannot be
  checked: amendment A4, "remote check unavailable, pushing binary");
- per-frame NPU time comes from the runtime's own profile when qnn-profile-viewer is available
  (scripts/latency_stats.py::qnn), else (call wall time) / N, labelled as such. Never mixed.

Phone side: writes only under /data/local/tmp/qnn/edge_demo (the run dir video_<ts> is removed
after the pull; --cleanup removes edge_demo). The runtime in /data/local/tmp/qnn/eval is used
read-only. Dry run: no device calls at all, every command is printed.
"""
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
import latency_stats as L  # noqa: E402
from phone_engine import (ADSP_TAIL, EXPECT_SOC, RUNTIME_FILES, PhoneError, decode_outputs,  # noqa: E402
                          detect_host_os, find_adb, load_manifest, sha256, wslpath_w)

LIBDIR = "/data/local/tmp/qnn/eval"          # runtime left by scripts/demo_device.sh (read-only)
OUR_DIR = "/data/local/tmp/qnn/edge_demo"     # the only phone dir we write to (shared with the image demo)
WSL_STAGE_ROOT = Path("/mnt/c/rwkv-demo-stage")
MIN_FREE_C = 1_000_000_000                     # refuse WSL staging below 1 GB free on C:
T_SMALL, T_MID, T_BIG = 30, 60, 180            # adb timeouts in seconds
VARIANT = "fp16_qnn"                           # file-name stem latency_stats.qnn expects (<variant>_profile.csv)
WALL_LABEL = "wall-clock incl. overhead, runtime timer unavailable"
RUNTIME_LABEL = "runtime timer: qnn-net-run NetRun per-execute time (qnn-profile-viewer EXECUTE rows)"
VIEWER_DIRS = ["$QNN_SDK_ROOT/bin/x86_64-linux-clang", "$QAIRT_SDK_ROOT/bin/x86_64-linux-clang",
               "~/qnn/qairt/2.51.0.260929/bin/x86_64-linux-clang"]


# ---------------------------------------------------------------- pure helpers (unit-tested in V3/V4)
def pick_serial(devices_text, explicit=None):
    """Serial to use. explicit (--serial / $ADB_SERIAL) wins; else exactly one attached device.
    devices_text = stdout of `adb devices -l`."""
    if explicit:
        return explicit
    rows = [ln.split() for ln in devices_text.replace("\r", "").splitlines()[1:] if ln.strip()]
    ready = [r[0] for r in rows if len(r) > 1 and r[1] == "device"]
    other = [f"{r[0]} ({r[1]})" for r in rows if len(r) > 1 and r[1] != "device"]
    if not ready:
        raise PhoneError("no usable device in 'adb devices -l'" + (f"; not ready: {other}" if other else "")
                         + ". Plug the phone in, unlock it and accept 'Allow USB debugging'.")
    if len(ready) > 1:
        raise PhoneError(f"more than one device attached: {ready}. Pass --serial SERIAL or set ADB_SERIAL.")
    return ready[0]


def parse_remote_check(text, want_bytes, want_sha):
    """Output of the remote size+sha check -> 'match' | 'mismatch' | 'missing' | 'unavailable'.
    'unavailable' = stat/sha256sum missing or the output does not parse (amendment A4)."""
    lines = [ln.strip() for ln in text.replace("\r", "").splitlines() if ln.strip()]
    if lines == ["MISSING"]:
        return "missing"
    size = next((int(ln) for ln in lines if ln.isdigit()), None)
    sha = next((m.group(1) for ln in lines for m in [re.match(r"^([0-9a-f]{64})\b", ln)] if m), None)
    if size is None or sha is None:
        return "unavailable"
    return "match" if (size == want_bytes and sha == want_sha) else "mismatch"


def parse_push_check(text, n):
    """Output of the A6 post-push check ('LIST_OK'/'LIST_MISSING' line, then the frame_*.raw count)
    -> (ok, reason)."""
    lines = [ln.strip() for ln in text.replace("\r", "").splitlines() if ln.strip()]
    has_list = "LIST_OK" in lines
    count = next((int(ln) for ln in lines if ln.isdigit()), None)
    if not has_list:
        return False, "list.txt missing in the inputs dir"
    if count is None:
        return False, f"could not count frame_*.raw (output: {text.strip()[:120]!r})"
    if count != n:
        return False, f"{count} frame_*.raw files on the phone, expected {n}"
    return True, "ok"


def validate_distinct_list(path, asset, n, dev_inputs_dir, local_dir):
    """qnn-net-run list with N DISTINCT entries: '# <input name>' header, then N absolute device
    paths under /data/local/tmp, all different, each naming a local raw file of exactly the
    manifest's input bytes. Raises PhoneError otherwise."""
    lines = Path(path).read_text().splitlines()
    head = f"# {asset['input']['name']}"
    if not lines or lines[0] != head:
        raise PhoneError(f"{path}: first line must be '{head}' (qnn-net-run list header)")
    body = lines[1:]
    if len(body) != n:
        raise PhoneError(f"{path}: {len(body)} entries, expected {n}")
    if len(set(body)) != n:
        raise PhoneError(f"{path}: entries must be distinct ({n - len(set(body))} duplicate(s))")
    for ln in body:
        if not ln.startswith("/data/local/tmp/") or not ln.startswith(dev_inputs_dir.rstrip("/") + "/"):
            raise PhoneError(f"{path}: '{ln}' is not an absolute path under {dev_inputs_dir}")
        local = Path(local_dir) / Path(ln).name
        if not local.exists():
            raise PhoneError(f"{path}: no local file {local} for '{ln}'")
        if local.stat().st_size != asset["input"]["bytes"]:
            raise PhoneError(f"{local}: {local.stat().st_size} B, manifest says {asset['input']['bytes']} B")


def fixture_times(csv_path, n):
    """Dry-run latency: per-frame NetRun ms from a saved qnn-profile-viewer CSV, parsed with
    latency_stats.qnn. If n exceeds the rows, the values are cycled in order (amendment A1)."""
    csv_path = Path(csv_path)
    assert csv_path.name == f"{VARIANT}_profile.csv", csv_path
    ms, _ = L.qnn(csv_path.parent, VARIANT)
    if not ms:
        raise PhoneError(f"no EXECUTE/NETRUN rows in {csv_path}")
    vals = [ms[i % len(ms)] for i in range(n)]
    src = f"simulated from {len(ms)}-frame fixture" + (", cycled" if n > len(ms) else "") + f" ({csv_path})"
    return {"ms": vals, "method": "simulated", "label": "simulated (dry run): " + src, "source": src,
            "note": f"fixture rows {len(ms)}, frames {n}"}


def find_profile_viewer():
    for d in VIEWER_DIRS:
        p = Path(os.path.expandvars(os.path.expanduser(d))) / "qnn-profile-viewer"
        if "$" not in str(p) and p.exists():
            return str(p)
    return shutil.which("qnn-profile-viewer")


def npu_times(run_dir, n, call_ms=None, viewer="auto", log=print):
    """Per-frame NPU ms for a pulled run. Runtime timer if a profile CSV exists (or can be made
    with qnn-profile-viewer) AND it has exactly n EXECUTE rows; otherwise (call wall ms) / n with
    WALL_LABEL. The method is always returned; the two are never mixed."""
    run_dir = Path(run_dir)
    csv = run_dir / f"{VARIANT}_profile.csv"
    note = ""
    if not csv.exists():
        viewer = find_profile_viewer() if viewer == "auto" else viewer
        logs = sorted(run_dir.glob("**/qnn-profiling-data*.log"))
        if not viewer:
            note = "qnn-profile-viewer not found (QNN_SDK_ROOT, QAIRT_SDK_ROOT, ~/qnn/qairt/2.51.0.260929, PATH)"
        elif not logs:
            note = f"no qnn-profiling-data*.log under {run_dir}"
        else:
            note = _convert_profile(viewer, logs[0], csv, run_dir / f"{VARIANT}_profile.txt", log)
    if csv.exists():
        ms, src = L.qnn(run_dir, VARIANT)
        if len(ms) == n:
            return {"ms": ms, "method": "runtime", "label": RUNTIME_LABEL, "source": str(csv), "note": note}
        note = f"runtime timer gave {len(ms)} rows for {n} frames, not used"
    if call_ms is None:
        raise PhoneError(f"no runtime timing and no call wall time for {run_dir} ({note})")
    return {"ms": [call_ms / n] * n, "method": "wall", "label": WALL_LABEL,
            "source": f"qnn-net-run call wall time {call_ms:.0f} ms / {n} frames (host clock around one adb call)",
            "note": note}


LIBCXX_DIR = Path("~/.local/share/sdk-libs/root/usr/lib/x86_64-linux-gnu").expanduser()  # user-local libc++ (no sudo)


def viewer_env(viewer, base=None):
    """Environment for the qnn-profile-viewer child ONLY: the SDK's bin dir on PATH and its lib dir (plus a
    user-local libc++ if present, or $QNN_VIEWER_LD_PATH) on LD_LIBRARY_PATH. The demo's own process keeps
    its environment, so SDK libraries never shadow the ones onnxruntime loads."""
    env = dict(os.environ if base is None else base)
    sdk = Path(viewer).resolve().parents[2]  # <sdk>/bin/x86_64-linux-clang/qnn-profile-viewer
    extra = [str(d) for d in (sdk / "lib" / "x86_64-linux-clang", LIBCXX_DIR) if d.is_dir()]
    extra += [p for p in env.get("QNN_VIEWER_LD_PATH", "").split(":") if p]
    env["LD_LIBRARY_PATH"] = ":".join(extra + [p for p in env.get("LD_LIBRARY_PATH", "").split(":") if p])
    env["PATH"] = str(Path(viewer).parent) + os.pathsep + env.get("PATH", "")
    env.setdefault("QNN_SDK_ROOT", str(sdk))
    env.setdefault("QAIRT_SDK_ROOT", str(sdk))
    return env


def _convert_profile(viewer, prof_log, csv, txt, log):
    args = ["--input_log", str(prof_log), "--output", str(csv)]
    tries = [[viewer] + args]
    if shutil.which("conda"):
        tries.append(["conda", "run", "-n", "qnn", viewer] + args)  # as scripts/demo_device.sh does
    last = ""
    env = viewer_env(viewer)
    for cmd in tries:
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=env)
            txt.write_text(r.stdout + r.stderr)
            if r.returncode == 0 and csv.exists():
                log(f"[timer] {' '.join(cmd[:4])} ... -> {csv.name}")
                return f"converted with {' '.join(cmd[:-4])}"
            last = f"rc={r.returncode}: {(r.stdout + r.stderr).strip()[-300:]}"
        except (OSError, subprocess.TimeoutExpired) as e:
            last = str(e)
        log(f"[timer] qnn-profile-viewer failed ({' '.join(cmd[:4])}): {last}")
    return f"qnn-profile-viewer failed: {last}"


def choose_stage(out_dir, host_os, dry_run, tag):
    """Local staging dir. Native Linux and every dry run: <out>/phone (never /mnt/c). Live WSL:
    adb.exe needs a plain Windows path, so C:\\rwkv-demo-stage\\video_<tag>, only after checking
    that C: has >= 1 GB free."""
    if dry_run or host_os != "wsl":
        return Path(out_dir) / "phone"
    free = shutil.disk_usage(str(WSL_STAGE_ROOT.parent)).free
    if free < MIN_FREE_C:
        raise PhoneError(f"C: has {free / 1e9:.2f} GB free (< 1 GB); refusing to stage under {WSL_STAGE_ROOT}")
    return WSL_STAGE_ROOT / f"video_{tag}"


# ---------------------------------------------------------------- the engine
class VideoPhone:
    def __init__(self, adb=None, dry_run=False, stage=None, log=print, serial=None, host_os="auto",
                 manifest=None, tag="TS", keep_stage=False):
        self.man = manifest or load_manifest()
        self.dry = dry_run
        self.log = log
        self.host_os = detect_host_os() if host_os in (None, "auto") else host_os
        self.wsl = self.host_os == "wsl"
        self.adb = find_adb(adb, self.host_os, dry_run)
        self.adb_name = "adb.exe" if self.wsl else "adb"
        self.serial = serial or ("<SERIAL>" if dry_run else None)
        self.tag = tag
        self.keep_stage = keep_stage
        self.stage = Path(stage)
        self.inputs_dir = self.stage / "inputs"
        self.pull_dir = self.stage / "pull"
        self.run_dev = f"{OUR_DIR}/video_{tag}"
        self.commands = []   # every adb call: what, cmd, timeout_s, ms
        self.canned = {}     # dry run only: fake stdout per 'what' (unit tests of the A4 branch)

    # ---- adb plumbing -----------------------------------------------------------------
    def hp(self, p):
        """Path as adb sees it. Live WSL: Windows path of a /mnt/c file. Dry run on WSL: the C: path
        the live run would use. Native: the Linux path."""
        p = Path(p)
        if not self.wsl:
            return str(p)
        if self.dry:
            if p.is_relative_to(self.stage):
                return "C:\\rwkv-demo-stage\\video_" + self.tag + "\\" + str(p.relative_to(self.stage)).replace("/", "\\")
            return "C:\\rwkv-demo-stage\\assets\\" + p.name if p.suffix == ".bin" else str(p)
        return wslpath_w(p)

    def _adb(self, args, timeout, what, with_serial=True, allow_fail=False):
        """One adb call. Returns (stdout, ms). Dry run: print only (stdout from self.canned)."""
        pre = ["-s", self.serial] if with_serial else []
        shown = f"{self.adb_name} " + " ".join(f'"{a}"' if " " in a else a for a in pre + args)
        rec = {"what": what, "cmd": shown, "timeout_s": timeout}
        self.commands.append(rec)
        if self.dry:
            self.log(f"  [dry] {shown}   (timeout {timeout} s)")
            rec["ms"] = None
            return self.canned.get(what, ""), None
        self.log(f"  [adb] {shown[:220]}")
        t0 = time.perf_counter()
        try:
            r = subprocess.run([self.adb] + pre + args, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise PhoneError(f"{what}: adb timed out after {timeout} s: {shown}")
        ms = (time.perf_counter() - t0) * 1000.0
        rec["ms"] = round(ms, 1)
        out = (r.stdout + r.stderr).replace("\r", "")
        if r.returncode != 0 and not allow_fail:
            raise PhoneError(f"{what} failed rc={r.returncode}: {shown}\n{out[-1200:]}")
        return out, ms

    def shell(self, cmd, timeout=T_SMALL, what="shell", allow_fail=False):
        return self._adb(["shell", cmd], timeout, what, allow_fail=allow_fail)

    # ---- device ------------------------------------------------------------------------
    def resolve_serial(self):
        if self.dry:
            self._adb(["devices", "-l"], T_SMALL, "list devices (live: picks the serial)", with_serial=False)
            return self.serial
        if self.serial:
            out, _ = self._adb(["get-state"], T_SMALL, "device state")
            if out.strip() != "device":
                raise PhoneError(f"device {self.serial} state is '{out.strip()}', not 'device'")
            return self.serial
        out, _ = self._adb(["devices", "-l"], T_SMALL, "list devices", with_serial=False)
        self.serial = pick_serial(out, None)
        self.log(f"[video] using device {self.serial}")
        return self.serial

    def doctor(self):
        soc, _ = self.shell("getprop ro.soc.model", what="soc model")
        files = [f"{LIBDIR}/{f}" for f in RUNTIME_FILES["qnn"]]
        ls, _ = self.shell("ls " + " ".join(files), what="runtime files", allow_fail=True)
        if self.dry:
            return {"soc": "not run (dry run)", "libdir": LIBDIR}
        soc = soc.strip()
        if soc != EXPECT_SOC:
            raise PhoneError(f"ro.soc.model is '{soc}', expected {EXPECT_SOC}: the SM8845 context binary will not load")
        missing = [f for f in files if f not in ls.split()]
        if missing:
            raise PhoneError(f"QNN runtime incomplete in {LIBDIR}, missing: {missing}\n{ls.strip()[-600:]}")
        model, _ = self.shell("getprop ro.product.model", what="phone model")
        return {"soc": soc, "model": model.strip(), "libdir": LIBDIR, "device_line": f"{model.strip()} ({soc})"}

    def binary_source(self, a):
        """Local file adb pushes. Live WSL: the C:\\rwkv-demo-stage\\assets copy the image demo also uses."""
        src = Path(a["local"])
        if not self.wsl or self.dry:
            return src
        cache = WSL_STAGE_ROOT / "assets"
        cache.mkdir(parents=True, exist_ok=True)
        dst = cache / a["file"]
        if not dst.exists() or dst.stat().st_size != a["bytes"]:
            shutil.copy2(src, dst)
        return dst

    def ensure_binary(self, a):
        """Push the context binary only if the phone copy's size + sha differ. If the check itself is
        unavailable (no stat / sha256sum, unparsable output): log and push (A4). STOP only if the push
        fails. Returns True if pushed, False if the phone copy matched, None in a plain dry run."""
        dev_bin = f"{OUR_DIR}/{a['file']}"
        check = (f"mkdir -p {self.run_dev}; if [ -f {dev_bin} ]; then stat -c %s {dev_bin}; "
                 f"sha256sum {dev_bin}; else echo MISSING; fi")
        out, _ = self.shell(check, timeout=T_MID, what="remote check", allow_fail=True)
        if self.dry and "remote check" not in self.canned:
            self.log("  [dry] live run pushes the binary only if the phone copy's size + sha256 differ")
            self._adb(["push", self.hp(self.binary_source(a)), dev_bin], T_BIG, "push binary (only if needed)")
            return None
        state = parse_remote_check(out, a["bytes"], a["sha256"])
        if state == "match":
            self.log(f"[video] phone copy of {a['file']} matches (size + sha256): not pushed")
            return False
        if state == "unavailable":
            self.log("[video] remote check unavailable, pushing binary"
                     + (f" (output: {out.strip()[:120]!r})" if out.strip() else ""))
        else:
            self.log(f"[video] phone copy of {a['file']} is {state}: pushing")
        _, ms = self._adb(["push", self.hp(self.binary_source(a)), dev_bin], T_BIG, "push binary")
        self.bin_push_ms = ms
        return True

    # ---- inputs ------------------------------------------------------------------------
    def write_inputs(self, xs, a):
        """xs: N model inputs (1,3,224,224) float32 NCHW. Writes inputs/frame_XXX.raw in the asset's
        device layout (NHWC transpose when the manifest says so, the image demo's rule)."""
        self.inputs_dir.mkdir(parents=True, exist_ok=True)
        for old in self.inputs_dir.glob("frame_*.raw"):
            old.unlink()
        inp = a["input"]
        names = []
        for i, x in enumerate(xs):
            arr = np.ascontiguousarray(x, dtype=np.float32)
            if inp["layout"] == "NHWC" and arr.ndim == 4:
                arr = np.ascontiguousarray(arr.transpose(0, 2, 3, 1))
            if list(arr.shape) != list(inp["shape"]):
                raise PhoneError(f"frame {i}: input shape {arr.shape} != manifest {inp['shape']}")
            name = f"frame_{i:03d}.raw"
            (self.inputs_dir / name).write_bytes(arr.tobytes())
            if (self.inputs_dir / name).stat().st_size != inp["bytes"]:
                raise PhoneError(f"{name}: size != manifest {inp['bytes']} B")
            names.append(name)
        return names

    def write_distinct_list(self, names, dev_inputs_dir, a):
        lst = self.inputs_dir / "list.txt"
        lst.write_text("\n".join([f"# {a['input']['name']}"] + [f"{dev_inputs_dir}/{n}" for n in names]) + "\n")
        validate_distinct_list(lst, a, len(names), dev_inputs_dir, self.inputs_dir)
        return lst

    # ---- the run -----------------------------------------------------------------------
    def verify_pushed_inputs(self, n):
        """A6: right after the directory push, check that R/inputs/list.txt exists and that exactly n
        frame_*.raw files are in R/inputs (catches adb nesting the folder one level deeper). On a
        problem, show what IS under R (ls -R | head -50) and STOP."""
        r = self.run_dev
        cmd = (f"if [ -f {r}/inputs/list.txt ]; then echo LIST_OK; else echo LIST_MISSING; fi; "
               f"ls {r}/inputs 2>/dev/null | grep -c '^frame_[0-9]*[.]raw$'")
        out, _ = self.shell(cmd, what="verify pushed inputs", allow_fail=True)
        if self.dry and "verify pushed inputs" not in self.canned:
            return
        ok, why = parse_push_check(out, n)
        if ok:
            self.log(f"[video] phone has {r}/inputs/list.txt and {n} frame raws")
            return
        tree, _ = self.shell(f"ls -R {r} | head -50", what="show phone run dir", allow_fail=True)
        raise PhoneError(f"pushed inputs not where qnn-net-run expects them: {why}.\n"
                         f"Expected {r}/inputs/list.txt and {n} x {r}/inputs/frame_*.raw. Under {r} the phone has:\n"
                         f"{tree.strip() or '(nothing listed)'}")

    def runner_cmd(self, a):
        r = self.run_dev
        return (f"cd {LIBDIR} && export LD_LIBRARY_PATH={LIBDIR} && export ADSP_LIBRARY_PATH='{LIBDIR};{ADSP_TAIL}' && "
                f"./qnn-net-run --backend libQnnHtp.so --retrieve_context {OUR_DIR}/{a['file']} "
                f"--input_list {r}/inputs/list.txt --output_dir {r}/out --perf_profile high_performance "
                f"--profiling_level basic --log_level warn > {r}/run.log 2>&1")

    def run_clip(self, xs, route="qnn", verify_sha=True):
        """One clip through the NPU. Returns a dict with outputs (N,192,14,14) or None in a dry run,
        and push / call / pull wall times measured separately on the host."""
        if route != "qnn":
            raise PhoneError(f"route '{route}' not implemented yet (hook for a later SNPE route; only qnn now)")
        a = dict(self.man["assets"]["vrwkv_qnn"])
        a["local"] = str(Path(self.man["local_root"]) / a["file"])
        p = Path(a["local"])
        if not p.exists() or p.stat().st_size != a["bytes"]:
            raise PhoneError(f"{p}: missing or size != manifest {a['bytes']} B (run 3_edge_demo/fetch_assets.py)")
        if verify_sha and sha256(p) != a["sha256"]:
            raise PhoneError(f"{p}: sha256 != manifest {a['sha256']}")
        n = len(xs)
        res = {"route": route, "asset": a["file"], "asset_bytes": a["bytes"], "n": n, "device_run_dir": self.run_dev,
               "stage": str(self.stage), "libdir": LIBDIR}
        self.resolve_serial()
        res["serial"] = self.serial
        res["doctor"] = self.doctor()
        names = self.write_inputs(xs, a)
        self.write_distinct_list(names, f"{self.run_dev}/inputs", a)
        self.bin_push_ms = None
        res["binary_pushed"] = self.ensure_binary(a)
        res["bin_push_ms"] = self.bin_push_ms
        _, res["push_ms"] = self._adb(["push", self.hp(self.inputs_dir), f"{self.run_dev}/"], T_BIG,
                                      f"push inputs ({n} raws + list.txt, one call)")
        self.verify_pushed_inputs(n)
        try:
            _, res["call_ms"] = self.shell(self.runner_cmd(a), timeout=T_BIG, what=f"qnn-net-run over {n} frames (one call)")
        except PhoneError as e:
            if not self.dry:  # fetch the runner log for the verbatim error, then STOP
                self.pull_dir.mkdir(parents=True, exist_ok=True)
                self._adb(["pull", f"{self.run_dev}/run.log", self.hp(self.pull_dir)], T_MID, "pull run.log (after failure)",
                          allow_fail=True)
                lg = self.pull_dir / "run.log"
                raise PhoneError(f"{e}\nrun.log tail:\n{lg.read_text()[-1500:] if lg.exists() else '(not pulled)'}")
            raise
        self.pull_dir.mkdir(parents=True, exist_ok=True)
        _, t1 = self._adb(["pull", f"{self.run_dev}/out", self.hp(self.pull_dir)], T_BIG, "pull outputs + profile (one call)")
        _, t2 = self._adb(["pull", f"{self.run_dev}/run.log", self.hp(self.pull_dir)], T_MID, "pull run.log")
        res["pull_ms"] = None if self.dry else t1 + t2
        assert self.run_dev.startswith(OUR_DIR + "/video_")
        self.shell(f"rm -rf {self.run_dev}", what="remove this run's phone dir (binary stays)")
        res["commands"] = self.commands
        if self.dry:
            res["outputs"] = None
            return res
        outs, files = decode_outputs(self.pull_dir / "out", a, n=n)
        if len(outs) != n:
            raise PhoneError(f"{len(outs)} Result_* outputs for {n} frames")
        res["outputs"] = outs
        return res

    def finish_stage(self, out_phone_dir):
        """Live WSL: copy the pulled files into the Linux run dir, then delete the C: stage dir unless
        --keep-stage. Native: drop the staged raws unless --keep-stage (pulled files stay for --from-run)."""
        if self.dry:
            return
        out_phone_dir = Path(out_phone_dir)
        if self.wsl:
            shutil.copytree(self.pull_dir, out_phone_dir / "pull", dirs_exist_ok=True)
            if not self.keep_stage and self.stage.is_relative_to(WSL_STAGE_ROOT) and self.stage.name.startswith("video_"):
                shutil.rmtree(self.stage)
                self.log(f"[video] removed stage {self.stage}")
        elif not self.keep_stage:
            for f in self.inputs_dir.glob("frame_*.raw"):
                f.unlink()

    def cleanup(self):
        """Remove OUR phone dir only (/data/local/tmp/qnn/edge_demo). Never anything else."""
        target = OUR_DIR
        assert target == "/data/local/tmp/qnn/edge_demo"
        self.resolve_serial()
        self.shell(f"rm -rf {target}", what="cleanup: remove our phone dir")
        out, _ = self.shell("ls /data/local/tmp/qnn", what="list /data/local/tmp/qnn after cleanup", allow_fail=True)
        return out
