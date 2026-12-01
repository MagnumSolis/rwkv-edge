#!/usr/bin/env python3
"""Fetch and verify the phone assets listed in 3_edge_demo/assets/manifest.json.

- VRWKV: `gh release download mlee-s1-artifacts-2026-11-14` (private release, REST via gh),
  verified against the release SHA256SUMS.txt AND the manifest sha256.
- ESRGAN DLC: copied from the P2 AI Hub output dir (--esrgan_dlc), verified against the manifest.
- The device-run tarball (for gate D2) is downloaded and extracted under <root>/release/eval_runs
  and never modified.
Writes <root>/assets_status.json (present / bytes / sha OK per asset). Exit 1 on any mismatch.

    python 3_edge_demo/fetch_assets.py [--root ~/rwkv-work/demo_assets] [--skip_download]
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
RELEASE = "mlee-s1-artifacts-2026-11-14"
REPO_GH = "MagnumSolis/rwkv-edge"
RELEASE2 = "edge-demo-esrgan-sm8845-2026-11-17"   # ESRGAN SM8845 context binary (P4, Aditya)
RELEASE2_FILES = ["esrgan_x4_128_htp.SM8845.bin", "SHA256SUMS_esrgan_sm8845.txt"]
RELEASE3 = "edge-demo-esrgan-aihub-dlc-2026-11-17"  # AI Hub ESRGAN DLC (compile jpr7xnneg), SNPE diagnostic
RELEASE3_FILES = ["esrgan_x4_128.dlc", "SHA256SUMS_esrgan_aihub_dlc.txt"]
RELEASE_FILES = ["vrwkv_cumsum_fp16_htp.SM8845.bin", "vrwkv_cumsum_fp32.dlc", "SHA256SUMS.txt",
                 "device_eval_runs_2026-11-14.tar.gz", "qnn_compile_config_and_log.tar.gz"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=None)
    ap.add_argument("--esrgan_dlc", type=Path,
                    default=Path("~/rwkv-work/esrgan/hub_outputs/esrgan_128/esrgan_x4_128.dlc").expanduser())
    ap.add_argument("--skip_download", action="store_true")
    args = ap.parse_args()
    man = json.loads((HERE / "assets" / "manifest.json").read_text())
    root = (args.root or Path(man["local_root"])).expanduser()
    rel = root / "release"
    rel.mkdir(parents=True, exist_ok=True)

    if not args.skip_download:
        for f in RELEASE_FILES:
            if not (rel / f).exists():
                print(f"[gh] downloading {f}", flush=True)
                subprocess.run(["gh", "release", "download", RELEASE, "-R", REPO_GH, "-p", f,
                                "-D", str(rel)], check=True)
        for f in RELEASE2_FILES:
            if not (rel / f).exists():
                print(f"[gh] downloading {f} ({RELEASE2})", flush=True)
                subprocess.run(["gh", "release", "download", RELEASE2, "-R", REPO_GH, "-p", f,
                                "-D", str(rel)], check=True)
        # the AI Hub DLC: only where it is not already on this machine (Lakshit's laptop has it
        # from the P2 run; Aditya's does not)
        if not (root / "esrgan_x4_128.dlc").exists() and not args.esrgan_dlc.exists():
            for f in RELEASE3_FILES:
                if not (rel / f).exists():
                    print(f"[gh] downloading {f} ({RELEASE3})", flush=True)
                    subprocess.run(["gh", "release", "download", RELEASE3, "-R", REPO_GH, "-p", f,
                                    "-D", str(rel)], check=True)
    sums = {}
    sum_files = [rel / n for n in ("SHA256SUMS.txt", "SHA256SUMS_esrgan_sm8845.txt",
                                   "SHA256SUMS_esrgan_aihub_dlc.txt") if (rel / n).exists()]
    for line in "\n".join(x.read_text() for x in sum_files).splitlines():
        if line.strip():
            h, name = line.split()
            sums[name] = h
    for tgz, sub in (("device_eval_runs_2026-11-14.tar.gz", "eval_runs"),
                     ("qnn_compile_config_and_log.tar.gz", "compile_cfg")):
        d = rel / sub
        if not d.exists() and (rel / tgz).exists():
            d.mkdir()
            with tarfile.open(rel / tgz) as t:
                t.extractall(d, filter="data")
            print(f"[tar] extracted {tgz} -> {d}")

    status, ok = {}, True
    for key, a in man["assets"].items():
        dst = root / a["file"]
        src = None
        if a["file"] in sums:
            src = rel / a["file"]
        elif key == "esrgan_snpe":
            src = args.esrgan_dlc
        if src and src.exists() and not dst.exists():
            shutil.copy2(src, dst)
        st = {"file": str(dst), "present": dst.exists()}
        if dst.exists():
            st["bytes"] = dst.stat().st_size
            st["sha256"] = sha256(dst)
            st["bytes_ok"] = st["bytes"] == a["bytes"]
            st["sha_ok"] = st["sha256"] == a["sha256"]
            if a["file"] in sums:
                st["release_sums_ok"] = st["sha256"] == sums[a["file"]]
            good = st["bytes_ok"] and st["sha_ok"] and st.get("release_sums_ok", True)
            ok &= good
            print(f"[{'OK ' if good else 'BAD'}] {key:12s} {a['file']}  {st['bytes']:,} B  sha {st['sha256'][:16]}")
        else:
            print(f"[---] {key:12s} {a['file']}  MISSING ({a['source'][:60]}...)")
            if a["bytes"] is not None:  # expected to exist
                ok = False
        status[key] = st
    (root / "assets_status.json").write_text(json.dumps(status, indent=2))
    print(f"-> {root / 'assets_status.json'}  {'ALL OK' if ok else 'PROBLEMS'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
