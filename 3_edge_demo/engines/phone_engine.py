"""Phone engine: OnePlus 15R (SM8845, Hexagon v81) over adb, from WSL2 or native Linux.

Host OS (auto-detected, --host-os to force): "wsl" if /proc/version mentions microsoft, else
"native". native = `adb` from PATH (or --adb / $DEMO_ADB), push/pull straight from Linux
paths, staging inside the run's output dir (no /mnt/c). wsl = the behaviour described below.

Design (3_edge_demo/PLAN.md P3, AGENTS.md 4a/4b/4c, scripts/demo_device.sh):
- adb.exe is the Windows platform-tools binary; every path given to it is a Windows path
  (wslpath -w). Files are staged under /mnt/c/rwkv-demo-stage/<tag>/ (= C:\\rwkv-demo-stage).
- Doctor: adb devices, ro.product.model / ro.soc.model, inventory of the runtime already on the
  phone under /data/local/tmp/qnn (depth <= 3), picks LIBDIR (the dir holding qnn-net-run /
  snpe-net-run) and reuses it in place. Saves `qnn-net-run --help` and `snpe-net-run --help`
  (decision D7) and derives the timing mode from them. Writes only under DEVICE_DIR
  (/data/local/tmp/qnn/edge_demo); never deletes or overwrites anything else.
- Routes: qnn = qnn-net-run --retrieve_context <SM8845 bin>, input list "# <name>" + device
  paths; snpe = snpe-net-run --container <dlc> --use_dsp, input list = absolute device paths,
  no header (pitfall 9). route "auto" prefers qnn when the asset exists.
- Timing: host wall clock around single adb calls (pitfall 14). Differential: per-frame ms =
  (T_{R+1} - T_1) / R. Mode "list": R+1 copies of the same frame in the input list (outputs are
  written for each; ESRGAN labelled as an upper bound). Mode "flag": if the runner's --help has
  a repeat flag (num_inferences / duration) the timing run uses it, with keep_num_outputs 1 if
  available; a separate 1-input run supplies the output to pull.
- Raw runtime files (qnn-profiling-data_*.log, execution_metadata.yaml, SNPEDiag_*.log, the
  runner's stdout log) are pulled for later extraction with SDK tools.
- Dry run: no device calls. Prints every command, validates assets (bytes + sha), writes and
  validates the raw inputs and both list files, resolves routes, flags missing assets.
"""
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MANIFEST = HERE.parent / "assets" / "manifest.json"
ADB_CANDIDATES = [
    "/mnt/c/platform-tools/adb.exe",
    "/mnt/c/platform-tools/platform-tools/adb.exe",
    "/mnt/c/platform-tools-latest-windows/platform-tools/adb.exe",
]
RUNTIME_FILES = {
    "qnn": ["qnn-net-run", "libQnnHtp.so", "libQnnSystem.so", "libQnnHtpV81Stub.so", "libQnnHtpV81Skel.so"],
    "qnn_optional": ["libQnnHtpV81.so", "libQnnHtpPrepare.so"],
    "snpe": ["snpe-net-run", "libSNPE.so", "libSnpeHtpV81Stub.so", "libSnpeHtpV81Skel.so"],
    "snpe_optional": ["libSnpeHtpPrepare.so"],
}
ADSP_TAIL = "/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp"
EXPECT_SOC = "SM8845"


class PhoneError(RuntimeError):
    """A STOP point: verbatim message for PLAN.md."""


class MissingAsset(PhoneError):
    pass


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wslpath_w(p):
    return subprocess.run(["wslpath", "-w", str(p)], capture_output=True, text=True, check=True).stdout.strip()


NATIVE_ADB_CANDIDATES = ["~/Android/Sdk/platform-tools/adb", "~/platform-tools/adb", "/usr/bin/adb"]


def detect_host_os():
    """'wsl' if the kernel is a WSL kernel, else 'native'."""
    try:
        return "wsl" if "microsoft" in Path("/proc/version").read_text().lower() else "native"
    except OSError:
        return "native"


def find_adb(explicit=None, host_os="wsl", dry_run=False):
    if host_os == "wsl":
        tried = [explicit, os.environ.get("DEMO_ADB")] + ADB_CANDIDATES
    else:
        tried = [explicit, os.environ.get("DEMO_ADB"), shutil.which("adb")] + \
                [str(Path(c).expanduser()) for c in NATIVE_ADB_CANDIDATES]
    for c in tried:
        if c and Path(c).exists():
            return str(c)
    if dry_run:  # commands are only printed; keep them concrete
        return "adb.exe" if host_os == "wsl" else "adb"
    raise PhoneError(f"adb not found ({host_os}). Tried --adb, $DEMO_ADB"
                     + (", PATH" if host_os == "native" else "") + f", {[t for t in tried[2:] if t]}")


def load_manifest(path=MANIFEST):
    man = json.loads(Path(path).read_text())
    man["local_root"] = str(Path(man["local_root"]).expanduser())
    return man


def decode_outputs(result_root, asset, n=None, file_hint=None):
    """Read Result_<i>/<output file> raw float32 tensors into an (N, *shape[1:]) array.
    Size of every file must equal asset["output"]["bytes"] (pitfall: raw extent)."""
    result_root = Path(result_root)
    out = asset["output"]
    shape = tuple(out["shape"])
    dirs = sorted([d for d in result_root.glob("Result_*") if d.is_dir()],
                  key=lambda d: int(d.name.split("_")[1]))
    if n is not None:
        dirs = dirs[:n]
    if not dirs:
        raise PhoneError(f"no Result_* dirs under {result_root}")
    arrs = []
    for d in dirs:
        f = d / (file_hint or out["file"])
        if not f.exists():
            cand = sorted(d.glob("*.raw"))
            if not cand:
                raise PhoneError(f"no output file in {d}")
            f = cand[0]
        size = f.stat().st_size
        if size != out["bytes"]:
            raise PhoneError(f"{f}: {size} B, manifest says {out['bytes']} B for {out['name']} {list(shape)}")
        arrs.append(np.fromfile(f, dtype=np.float32).reshape(shape[1:]))
    return np.stack(arrs), [str(d / (file_hint or out["file"])) for d in dirs]


class PhoneEngine:
    name = "phone"

    def __init__(self, manifest=None, adb=None, dry_run=False, assume_libdir="/data/local/tmp/qnn/eval",
                 stage_root=None, tag=None, log=print, host_os="auto", stage_dir=None):
        self.man = manifest or load_manifest()
        self.dry = dry_run
        self.log = log
        self.host_os = detect_host_os() if host_os in (None, "auto") else host_os
        self.wsl = self.host_os == "wsl"
        self.adb = find_adb(adb, self.host_os, dry_run)
        self.adb_name = "adb.exe" if self.wsl else "adb"
        self.adb_w = self.hp(self.adb) if Path(self.adb).exists() else self.adb
        self.tag = tag or datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        if stage_root is None:
            stage_root = ("/mnt/c/rwkv-demo-stage" if self.wsl
                          else str(Path("~/rwkv-work/demo_out/phone_engine").expanduser()))
        self.stage = Path(stage_dir) if stage_dir else Path(stage_root) / self.tag
        (self.stage / "pull").mkdir(parents=True, exist_ok=True)
        (self.stage / "doctor").mkdir(exist_ok=True)
        self.dev = self.man["device_dir"]
        self.libdir = assume_libdir
        self.help = {}
        self.timing_flags = {"qnn": {}, "snpe": {}}
        self.commands = []     # every adb command, in order (for the report / dry run)
        self.doctor_report = None

    # ---- adb plumbing -----------------------------------------------------------------
    def hp(self, p):
        """Path as adb sees it: Windows path under WSL (adb.exe), plain Linux path natively."""
        return wslpath_w(p) if self.wsl else str(p)

    def _run(self, args, timeout=600, what=""):
        """Run adb.exe with the given args. In dry-run: print only."""
        cmd = [self.adb] + args
        shown = f"{self.adb_name} " + " ".join(f'"{a}"' if " " in a else a for a in args)
        self.commands.append({"what": what, "cmd": shown})
        if self.dry:
            self.log(f"  [dry] {shown}")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        self.log(f"  [adb] {shown[:200]}")
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        r.stdout = r.stdout.replace("\r", "")
        r.stderr = r.stderr.replace("\r", "")
        if r.returncode != 0:
            raise PhoneError(f"{what or 'adb'} failed rc={r.returncode}: {shown}\nstdout: {r.stdout[-800:]}\nstderr: {r.stderr[-800:]}")
        return r

    def shell(self, cmd, timeout=600, what=""):
        return self._run(["shell", cmd], timeout=timeout, what=what or "shell")

    def push(self, local, device_path, what="push"):
        return self._run(["push", self.hp(local), device_path], what=what)

    def staged_asset(self, a):
        """Assets live under ~/rwkv-work (a \\wsl.localhost UNC path for Windows adb.exe); copy
        each once into C:\\rwkv-demo-stage\\assets so adb.exe pushes from a plain C: path."""
        if not self.wsl:  # native adb reads the Linux path directly
            if Path(a["local"]).stat().st_size != a["bytes"]:
                raise PhoneError(f"{a['local']}: size != manifest {a['bytes']} B")
            return Path(a["local"])
        cache = self.stage.parent / "assets"
        cache.mkdir(parents=True, exist_ok=True)
        dst = cache / a["file"]
        if not dst.exists() or dst.stat().st_size != a["bytes"]:
            shutil.copy2(a["local"], dst)
        if dst.stat().st_size != a["bytes"]:
            raise PhoneError(f"staged copy {dst} has {dst.stat().st_size} B, expected {a['bytes']}")
        return dst

    def pull(self, device_path, local_dir, what="pull"):
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        return self._run(["pull", device_path, self.hp(local_dir)], what=what)

    def timed_shell(self, cmd, what):
        """Host wall clock around one adb shell call (pitfall 14). Returns (ms, result)."""
        t0 = time.perf_counter()
        r = self.shell(cmd, what=what)
        ms = (time.perf_counter() - t0) * 1000.0
        return ms, r

    def env_prefix(self):
        return (f"cd {self.libdir} && export LD_LIBRARY_PATH={self.libdir} && "
                f"export ADSP_LIBRARY_PATH='{self.libdir};{ADSP_TAIL}'")

    # ---- doctor -----------------------------------------------------------------------
    def doctor(self):
        rep = {"adb": self.adb, "adb_windows": self.adb_w, "host_os": self.host_os, "dry_run": self.dry}
        if self.dry:
            rep.update(note="dry run: no device queried; LIBDIR assumed", libdir=self.libdir,
                       device_line="not run (dry run)")
            self.doctor_report = rep
            self.log(f"[doctor] dry run; assuming runtime at {self.libdir}")
            return rep
        devs = self._run(["devices", "-l"], what="adb devices").stdout
        lines = [ln for ln in devs.splitlines()[1:] if ln.strip()]
        rep["devices"] = lines
        if not any("device" in ln.split()[1:2] for ln in lines):
            raise PhoneError(f"no device in 'adb devices -l':\n{devs}")
        rep["model"] = self.shell("getprop ro.product.model", what="getprop model").stdout.strip()
        rep["soc"] = self.shell("getprop ro.soc.model", what="getprop soc").stdout.strip()
        rep["device_line"] = f"{rep['model']} ({rep['soc']})"
        if rep["soc"] != EXPECT_SOC:
            self.log(f"[doctor] WARNING: ro.soc.model {rep['soc']} != {EXPECT_SOC}; SM8845 context binaries will not load")
        files = self.shell("find /data/local/tmp/qnn -maxdepth 3 -type f 2>/dev/null",
                           what="inventory").stdout.splitlines()
        where = {}
        for f in files:
            where.setdefault(Path(f).name, []).append(str(Path(f).parent))
        rep["inventory"] = {k: where.get(k, []) for grp in RUNTIME_FILES.values() for k in grp}
        # LIBDIR = dir with qnn-net-run, else snpe-net-run, else the dir holding most libs
        # prefer a dir holding BOTH runners (on the 15R: /data/local/tmp/qnn/eval; the top-level
        # /data/local/tmp/qnn also has qnn-net-run but no SNPE files)
        both = [d for d in where.get("qnn-net-run", []) if d in where.get("snpe-net-run", [])]
        cands = both or where.get("qnn-net-run") or where.get("snpe-net-run") or []
        if self.libdir in cands:
            pass  # keep the assumed LIBDIR (default /data/local/tmp/qnn/eval) when it qualifies
        elif cands:
            self.libdir = cands[0]
        rep["libdir"] = self.libdir
        rep["missing"] = {}
        for route in ("qnn", "snpe"):
            miss = [f for f in RUNTIME_FILES[route] if self.libdir not in where.get(f, [])]
            rep["missing"][route] = miss
            self.log(f"[doctor] {route}: {'complete' if not miss else 'MISSING ' + ', '.join(miss)} in {self.libdir}")
        # help texts (decision D7)
        self.shell(f"mkdir -p {self.dev}", what="mkdir demo dir")
        for runner, key in (("qnn-net-run", "qnn"), ("snpe-net-run", "snpe")):
            if self.libdir in where.get(runner, []):
                r = subprocess.run([self.adb, "shell", f"{self.env_prefix()} && ./{runner} --help"],
                                   capture_output=True, text=True, timeout=120)
                txt = (r.stdout + r.stderr).replace("\r", "")
                (self.stage / "doctor" / f"{runner}_help.txt").write_text(txt)
                self.help[key] = txt
                self.timing_flags[key] = self._timing_flags(txt)
                self.log(f"[doctor] {runner} --help saved; timing flags found: {self.timing_flags[key] or 'none'}")
        rep["timing_flags"] = self.timing_flags
        (self.stage / "doctor" / "doctor.json").write_text(json.dumps(rep, indent=2))
        self.doctor_report = rep
        return rep

    @staticmethod
    def _timing_flags(help_text):
        found = {}
        for flag in ("num_inferences", "duration", "keep_num_outputs"):
            m = re.search(rf"--{flag}\b", help_text)
            if m:
                found[flag] = m.group(0)
        return found

    def timing_mode(self, route):
        f = self.timing_flags.get(route, {})
        if "num_inferences" in f:
            return "flag", f
        return "list", f

    # ---- assets / routes ---------------------------------------------------------------
    def asset(self, key):
        a = dict(self.man["assets"][key])
        a["key"] = key
        a["local"] = str(Path(self.man["local_root"]) / a["file"]) if a["file"] else None
        a["present"] = bool(a["local"]) and Path(a["local"]).exists()
        return a

    def resolve(self, model, route="auto"):
        keys = [k for k, a in self.man["assets"].items() if a["model"] == model]
        order = ["qnn", "snpe"] if route == "auto" else [route]
        tried = []
        for r in order:
            for k in keys:
                a = self.asset(k)
                if a["route"] == r:
                    if a["present"]:
                        return a
                    tried.append(f"{k}: {a['file']} missing locally ({a['source'][:70]})")
        raise MissingAsset(f"no usable asset for {model} with route {route}: " + "; ".join(tried))

    def check_asset(self, a, verify_sha=True):
        p = Path(a["local"])
        size = p.stat().st_size
        if size != a["bytes"]:
            raise PhoneError(f"{p}: {size} B != manifest {a['bytes']} B")
        if verify_sha:
            h = sha256(p)
            if h != a["sha256"]:
                raise PhoneError(f"{p}: sha256 {h} != manifest {a['sha256']}")
        return size

    # ---- inputs / lists ----------------------------------------------------------------
    def write_input(self, a, x):
        """x = model input as produced by preprocess (NCHW). Writes the raw file in the asset's
        device layout and validates its size against the manifest."""
        inp = a["input"]
        arr = np.ascontiguousarray(x, dtype=np.float32)
        if inp["layout"] == "NHWC" and arr.ndim == 4:
            arr = np.ascontiguousarray(arr.transpose(0, 2, 3, 1))
        if list(arr.shape) != list(inp["shape"]):
            raise PhoneError(f"{a['key']}: input shape {arr.shape} != manifest {inp['shape']}")
        local = self.stage / f"{a['model']}_input.raw"
        local.write_bytes(arr.tobytes())
        size = local.stat().st_size
        if size != inp["bytes"]:
            raise PhoneError(f"{local}: {size} B != manifest {inp['bytes']} B")
        return local, size

    def write_list(self, a, n, device_input):
        """qnn: '# <name>' header + paths; snpe: absolute paths only (pitfall 9)."""
        lines = [device_input] * n
        if a["route"] == "qnn":
            lines = [f"# {a['input']['name']}"] + lines
        local = self.stage / f"list_{a['model']}_{a['route']}_{n}.txt"
        local.write_text("\n".join(lines) + "\n")
        self.validate_list(local, a, n, device_input)
        return local

    @staticmethod
    def validate_list(local, a, n, device_input):
        txt = Path(local).read_text().splitlines()
        if a["route"] == "qnn":
            if txt[0] != f"# {a['input']['name']}":
                raise PhoneError(f"{local}: qnn list must start with '# {a['input']['name']}'")
            body = txt[1:]
        else:
            if txt[0].startswith("#"):
                raise PhoneError(f"{local}: snpe list must have NO header (pitfall 9)")
            body = txt
        if len(body) != n or any(ln != device_input for ln in body):
            raise PhoneError(f"{local}: expected {n} lines of {device_input}")
        if not device_input.startswith("/data/local/tmp/"):
            raise PhoneError(f"{local}: device paths must be absolute under /data/local/tmp")

    # ---- runner commands ----------------------------------------------------------------
    def runner_cmd(self, a, list_dev, out_dev, log_dev, extra=""):
        if a["route"] == "qnn":
            core = (f"./qnn-net-run --backend libQnnHtp.so --retrieve_context {self.dev}/{a['file']} "
                    f"--input_list {list_dev} --output_dir {out_dev} --perf_profile high_performance "
                    f"--profiling_level basic --log_level warn{extra}")
        else:
            core = (f"./snpe-net-run --container {self.dev}/{a['file']} --input_list {list_dev} "
                    f"--output_dir {out_dev} --use_dsp --perf_profile high_performance "
                    f"--profiling_level basic{extra}")
        return f"{self.env_prefix()} && rm -rf {out_dev} && {core} > {log_dev} 2>&1"

    # ---- the measurement -----------------------------------------------------------------
    def run_model(self, model, x, route="auto", repeats=20, verify_sha=True, pull_all=False):
        a = self.resolve(model, route)
        self.check_asset(a, verify_sha)
        mode, flags = self.timing_mode(a["route"])
        res = {"model": model, "asset": a["key"], "file": a["file"], "route": a["route"],
               "asset_bytes": a["bytes"], "asset_sha256": a["sha256"], "repeats": repeats,
               "timing_mode": mode, "timing_flags": flags, "libdir": self.libdir}
        self.log(f"[{model}] route {a['route']} asset {a['file']} timing mode {mode}")

        local_in, _ = self.write_input(a, x)
        dev_in = f"{self.dev}/{model}_input.raw"
        self.shell(f"mkdir -p {self.dev}", what="mkdir demo dir")
        self.push(self.staged_asset(a), f"{self.dev}/{a['file']}", what=f"push {a['file']}")
        self.push(local_in, dev_in, what=f"push {model} input")
        list1 = self.write_list(a, 1, dev_in)
        self.push(list1, f"{self.dev}/{list1.name}", what="push list 1")
        out1, log1 = f"{self.dev}/out_{model}_1", f"{self.dev}/out_{model}_1.log"
        cmd1 = self.runner_cmd(a, f"{self.dev}/{list1.name}", out1, log1)

        if mode == "list":
            listR = self.write_list(a, repeats + 1, dev_in)
            self.push(listR, f"{self.dev}/{listR.name}", what=f"push list {repeats + 1}")
            outR, logR = f"{self.dev}/out_{model}_{repeats + 1}", f"{self.dev}/out_{model}_{repeats + 1}.log"
            cmdR = self.runner_cmd(a, f"{self.dev}/{listR.name}", outR, logR)
            res["label"] = (f"includes writing each {a['output']['bytes'] / 1e6:.1f} MB output to phone storage (upper bound)"
                            if a["output"]["bytes"] >= 1_000_000 else "")
        else:
            keep = " --keep_num_outputs 1" if "keep_num_outputs" in flags else ""
            outR, logR = f"{self.dev}/out_{model}_rep{repeats + 1}", f"{self.dev}/out_{model}_rep{repeats + 1}.log"
            cmd1 = self.runner_cmd(a, f"{self.dev}/{list1.name}", out1, log1, extra=f" --num_inferences 1{keep}")
            cmdR = self.runner_cmd(a, f"{self.dev}/{list1.name}", outR, logR,
                                   extra=f" --num_inferences {repeats + 1}{keep}")
            res["label"] = f"repeat flag --num_inferences{keep}"
        res["cmd_1"], res["cmd_R"] = cmd1, cmdR

        t1, _ = self.timed_shell(cmd1, what=f"{model} run x1 (round trip)")
        tR, _ = self.timed_shell(cmdR, what=f"{model} run x{repeats + 1} (timing)")
        res.update(t1_ms=t1, tR_ms=tR, per_frame_ms=(tR - t1) / repeats if not self.dry else None,
                   round_trip_ms=t1)
        if not self.dry:
            self.log(f"[{model}] T1 {t1:.0f} ms, T{repeats + 1} {tR:.0f} ms -> {(tR - t1) / repeats:.2f} ms/frame (differential, R={repeats})")

        # pull outputs + runtime files
        pull_dir = self.stage / "pull" / model
        self.pull(out1, pull_dir / "out_1", what=f"pull {model} outputs (1)")
        self.pull(log1, pull_dir, what=f"pull {model} log (1)")
        self.pull(logR, pull_dir, what=f"pull {model} log (R)")
        if mode == "list" and (pull_all or a["output"]["bytes"] < 1_000_000):
            self.pull(outR, pull_dir / f"out_{repeats + 1}", what=f"pull {model} outputs (R+1)")
        else:  # only the runtime/profile files of the timing run
            for pat in a["runtime_files"]:
                self.pull(f"{outR}/{pat.replace('*', '0')}", pull_dir / f"out_{repeats + 1}_runtime",
                          what=f"pull {model} runtime file {pat}")
        res["pull_dir"] = str(pull_dir)
        if self.dry:
            res["outputs"] = None
            return res
        src = pull_dir / "out_1" / Path(out1).name
        if not src.exists():
            src = pull_dir / "out_1"
        outs, files = decode_outputs(src, a, n=1)
        res["output_files"] = files
        res["outputs"] = outs
        rep_dir = pull_dir / f"out_{repeats + 1}" / Path(outR).name
        if rep_dir.exists():
            try:
                outs_all, _ = decode_outputs(rep_dir, a)
                res["outputs_all"] = outs_all
            except PhoneError as e:
                self.log(f"[{model}] repeated outputs not decoded: {e}")
        return res

    # ---- dry run ------------------------------------------------------------------------
    def dry_report(self, models, route, repeats, xs, verify_sha=True):
        """Validate everything that can be validated without a device."""
        rep = {"host_os": self.host_os, "adb": self.adb, "adb_windows": self.adb_w, "stage": str(self.stage),
               "stage_windows": self.hp(self.stage), "libdir_assumed": self.libdir, "models": {}}
        self.log(f"[dry] host OS = {self.host_os}; {self.adb_name} = {self.adb_w}")
        self.log(f"[dry] staging = {rep['stage_windows']}  device dir = {self.dev}  LIBDIR (assumed) = {self.libdir}")
        for m in models:
            try:
                r = self.run_model(m, xs[m], route=route, repeats=repeats, verify_sha=verify_sha)
                r.pop("outputs", None)
                r["status"] = "OK"
                rep["models"][m] = r
                self.log(f"[dry] {m}: route {r['route']} asset {r['file']} ({r['asset_bytes']:,} B, sha OK) "
                         f"input {Path(self.stage / f'{m}_input.raw').stat().st_size:,} B lists OK")
            except MissingAsset as e:
                rep["models"][m] = {"status": "MISSING_ASSET", "error": str(e)}
                self.log(f"[dry] {m}: MISSING ASSET: {e}")
        rep["commands"] = self.commands
        (self.stage / "dry_run.json").write_text(json.dumps(rep, indent=2, default=str))
        return rep


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Phone doctor only: device, SoC, runtime inventory, runner --help")
    ap.add_argument("--doctor", action="store_true", required=True)
    ap.add_argument("--adb", default=None)
    ap.add_argument("--host-os", choices=["auto", "wsl", "native"], default="auto")
    a = ap.parse_args()
    eng = PhoneEngine(adb=a.adb, host_os=a.host_os)
    try:
        r = eng.doctor()
    except PhoneError as e:
        print(f"[doctor] STOP: {e}")
        raise SystemExit(1)
    print(f"[doctor] host OS {eng.host_os}; device {r['device_line']}; LIBDIR {r['libdir']}; "
          f"missing {r['missing']}; report {eng.stage / 'doctor' / 'doctor.json'}")
    raise SystemExit(0 if not any(r["missing"].values()) and r.get("soc") == EXPECT_SOC else 1)
