"""Metrics, automatic bug-STOPs and the pre-registered verdict (doc 18 §2, §6.3-6.4, D4, D8).

    python3 evaluate.py [--seeds 0 1 2]   # needs ~/hofar-work/scores from score.py
    python3 evaluate.py --variant big --seeds 0 --test-tag fresh     # follow-ups (doc 18 §11)

Writes results/[<variant>_<test-tag>_]metrics.json and *.png (no prefix for the core run).
Exit code 4 if a bug-STOP fires.
"""
import argparse
import json
import os
import sys

import numpy as np

import config as C

DETECTORS = ("s1", "s2", "bdiff", "bcent", "f1a", "f1b", "f1c")
AGGS = ("max", "mean")
AGGS_OF = {"f1a": ("max",), "f1b": ("max",), "f1c": ("max",)}     # F1 scores are defined as max_t
WIN0 = {"f1b": 6}                       # first frame of each detector's per-frame series (default WIN[0])
NONCAUSAL = ("f1a", "f1c")              # use the whole-clip median, so pre-t* equality is not expected
VERDICT = ("s1", "max")
LEARNED = ("s1", "s2", "f1a", "f1b", "f1c")
LABEL = {"s1": "S1 learned next-frame error", "s2": "S2 latent acceleration",
         "bdiff": "B-diff frame difference", "bcent": "B-cent centroid acceleration",
         "f1a": "F1a peak/median of S1", "f1b": "F1b causal z of S1", "f1c": "F1c robust z of S1"}


def f1_frames(r):
    """F1 variants (doc 18 §11) from per-frame S1 errors r (N, 17) over frames 3..19 only."""
    med = np.median(r, axis=1, keepdims=True)
    mad = np.median(np.abs(r - med), axis=1, keepdims=True)
    out = {"f1a": r / med, "f1c": (r - med) / (1.4826 * mad + 0.05 * med)}
    z = []
    for t in range(6, C.WIN[1] + 1):
        j = t - C.WIN[0]
        mu, sd = r[:, :j].mean(axis=1), r[:, :j].std(axis=1)
        z.append((r[:, j] - mu) / (sd + 0.05 * mu))
    out["f1b"] = np.stack(z, axis=1)
    return out


def load(seed, split, name, variant="core"):
    pre = "" if variant == "core" else f"{variant}_"
    with np.load(os.path.join(C.SCORE_DIR, f"{pre}seed{seed}_{split}_{name}.npz")) as z:
        d = {k: z[k] for k in z.files}
    d.update(f1_frames(d["s1"]))
    return d


def agg(frames, how):
    return frames.max(axis=1) if how == "max" else frames.mean(axis=1)


def auc(neg, pos):
    """ROC AUC = P(pos > neg) + 0.5 P(tie), via ranks. neg/pos: (..., n) arrays (batched)."""
    from scipy.stats import rankdata
    allv = np.concatenate([neg, pos], axis=-1)
    r = rankdata(allv, axis=-1)
    n0, n1 = neg.shape[-1], pos.shape[-1]
    return (r[..., n0:].sum(axis=-1) - n1 * (n1 + 1) / 2) / (n0 * n1)


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(C.MODEL_SEEDS))
    ap.add_argument("--variant", default="core", choices=["core", "big", "tex"])
    ap.add_argument("--val-tag", default="val")
    ap.add_argument("--test-tag", default="test")
    args = ap.parse_args()
    seeds = args.seeds
    prefix = "" if (args.variant, args.test_tag) == ("core", "test") else f"{args.variant}_{args.test_tag}_"
    rng = np.random.default_rng(12345)
    stops, flags = [], []

    # ---------------------------------------------------------------- load + bug checks
    # logical keys "val"/"test" map to the data tags given on the command line
    S = {s: {} for s in seeds}
    for s in seeds:
        for split, tag, names in (
                ("val", args.val_tag, ["real_base", "real_bounce", *C.FAKES]),
                ("test", args.test_tag, ["real_base", "real_bounce", *C.FAKES, "ordinary", *C.HARDNEGS])):
            for n in names:
                S[s][(split, n)] = load(s, tag, n, args.variant)
        for key, d in S[s].items():
            for det in DETECTORS:
                if not np.isfinite(d[det]).all():
                    stops.append(f"seed {s} {key} {det}: NaN/Inf")
        for split in ("val", "test"):
            for f in C.FAKES:
                real = S[s][(split, "real_bounce" if f == "wrongrefl" else "real_base")]
                fake = S[s][(split, f)]
                for det in DETECTORS:
                    # causality: per-frame scores identical before t* (window frame t = WIN0 + j)
                    w0 = WIN0.get(det, C.WIN[0])
                    pre = np.arange(w0, C.WIN[1] + 1)[None, :] < fake["t_star"][:, None]
                    dmax = np.abs(real[det] - fake[det])[pre].max(initial=0.0)
                    if det not in NONCAUSAL and dmax > 1e-5 * max(1.0, np.abs(real[det]).max()):
                        stops.append(f"seed {s} {split}/{f} {det}: scores differ BEFORE t* "
                                     f"(max |d| {dmax:.2e}) -> leakage")
                    for a in AGGS_OF.get(det, AGGS):
                        if np.abs(agg(real[det], a) - agg(fake[det], a)).max() < 1e-9:
                            stops.append(f"seed {s} {split}/{f} {det}-{a}: identical real/fake scores")

    # ---------------------------------------------------------------- per-seed metrics
    per_seed = {}
    boot = {}          # (metric key) -> (n_seeds, N_BOOT) for mean-over-seeds CIs
    n_test, n_val = C.N_TEST, C.N_VAL_FAKE
    bi_test = rng.integers(n_test, size=(C.N_BOOT, n_test))
    bi_val = rng.integers(n_val, size=(C.N_BOOT, n_val))
    for s in seeds:
        m = {}
        for det in DETECTORS:
            for a in AGGS_OF.get(det, AGGS):
                key = f"{det}-{a}"
                g = lambda split, n: agg(S[s][(split, n)][det], a)
                r = {"auc": {}, "auc_boot": {}}
                for f in C.FAKES:
                    neg = g("test", "real_bounce" if f == "wrongrefl" else "real_base")
                    pos = g("test", f)
                    r["auc"][f] = float(auc(neg, pos))
                    boot.setdefault((key, "auc", f), []).append(auc(neg[bi_test], pos[bi_test]))
                vf = np.stack([g("val", f) for f in C.FAKES])            # (4, n_val)
                tau = float(np.quantile(vf.ravel(), 1 - C.TAU_CATCH))
                tau_b = np.quantile(vf[:, bi_val].transpose(1, 0, 2).reshape(C.N_BOOT, -1),
                                    1 - C.TAU_CATCH, axis=1)             # tau uncertainty too
                r["tau"] = tau
                r["far"], r["recall_test"] = {}, {}
                for h in (*C.HARDNEGS, "ordinary"):
                    x = g("test", h)
                    r["far"][h] = float((x > tau).mean())
                    boot.setdefault((key, "far", h), []).append((x[bi_test] > tau_b[:, None]).mean(1))
                for f in C.FAKES:
                    r["recall_test"][f] = float((g("test", f) > tau).mean())
                r["recall_val_pooled"] = float((vf.ravel() > tau).mean())
                del r["auc_boot"]
                m[key] = r
        # localization (secondary): argmax_t of S1 within 1 frame of t*
        loc = {}
        for f in ("teleport", "vchange", "wrongrefl"):
            d = S[s][("test", f)]
            tmax = C.WIN[0] + d["s1"].argmax(axis=1)
            loc[f] = float((np.abs(tmax - d["t_star"]) <= 1).mean())
        m["localization_s1"] = loc
        # honest-bounce surprise (F2 diagnostic; bounce times used ONLY here, never in a score)
        B = bounce_mask(args.test_tag)
        r = S[s][("test", "real_bounce")]["s1"]
        m["bounce_surprise"] = float(np.median(r[B]) / np.median(r[~B]))
        # paired win-rate at the event: fake's per-frame S1 > its paired real's at the frame of
        # largest median excess in t*..t*+1 (teleport/jitter t*, vchange/wrongrefl t*+1)
        m["paired_winrate_s1"] = paired_winrates(S[s])
        per_seed[s] = m
        for key in m:
            if key.startswith(DETECTORS) and "auc" in m[key]:
                for f, v in m[key]["auc"].items():
                    if v < 0.5:
                        msg = f"seed {s} {key} AUC({f}) = {v:.3f} < 0.5"
                        # D9: STOP only for learned detectors; baselines are flagged
                        (stops if key.startswith(LEARNED) else flags).append(msg)

    # ---------------------------------------------------------------- mean over seeds + CIs
    summary = {}
    for det in DETECTORS:
        for a in AGGS_OF.get(det, AGGS):
            key = f"{det}-{a}"
            e = {"auc": {}, "auc_std": {}, "auc_ci95": {}, "far": {}, "far_std": {}, "far_ci95": {},
                 "tau": [per_seed[s][key]["tau"] for s in seeds],
                 "recall_test": {f: float(np.mean([per_seed[s][key]["recall_test"][f] for s in seeds]))
                                 for f in C.FAKES}}
            for f in C.FAKES:
                v = [per_seed[s][key]["auc"][f] for s in seeds]
                e["auc"][f], e["auc_std"][f] = float(np.mean(v)), float(np.std(v))
                e["auc_ci95"][f] = ci(np.mean(boot[(key, "auc", f)], axis=0))
            for h in (*C.HARDNEGS, "ordinary"):
                v = [per_seed[s][key]["far"][h] for s in seeds]
                e["far"][h], e["far_std"][h] = float(np.mean(v)), float(np.std(v))
                e["far_ci95"][h] = ci(np.mean(boot[(key, "far", h)], axis=0))
            e["band"] = band(e)
            summary[key] = e
    loc = {f: float(np.mean([per_seed[s]["localization_s1"][f] for s in seeds]))
           for f in ("teleport", "vchange", "wrongrefl")}

    vkey = "-".join(VERDICT)
    verdict = summary[vkey]["band"]
    bsur = [per_seed[s]["bounce_surprise"] for s in seeds]
    win = {k: float(np.mean([per_seed[s]["paired_winrate_s1"][k] for s in seeds]))
           for k in per_seed[seeds[0]]["paired_winrate_s1"]}
    out = {"variant": args.variant, "val_tag": args.val_tag, "test_tag": args.test_tag,
           "seeds": seeds, "verdict_detector": vkey, "verdict": verdict,
           "bug_stops": stops, "flags_D9": flags, "summary": summary, "localization_s1": loc,
           "bounce_surprise_s1": {"mean": float(np.mean(bsur)), "per_seed": bsur},
           "paired_winrate_s1": win,
           "per_seed": {str(s): per_seed[s] for s in seeds},
           "notes": {"tau": "per score: 10th percentile of THAT score over pooled val fakes, per "
                            "seed (D4, D12)",
                     "far": "fraction of test set with score > tau",
                     "ci95": "bootstrap over test sequences (and val fakes for tau), 1000 "
                             "resamples, mean over seeds (D8)"}}
    with open(os.path.join(C.RESULTS, f"{prefix}metrics.json"), "w") as f:
        json.dump(out, f, indent=1)
    plots(S, seeds, summary, prefix)
    print_tables(summary, loc, verdict, vkey)
    print(f"\nHonest-bounce surprise (median S1 at bounce / non-bounce frames): {np.mean(bsur):.3f} "
          f"(per seed {', '.join(f'{b:.3f}' for b in bsur)})")
    print("Paired win-rate at the event (S1, fake > paired real): "
          + ", ".join(f"{k} {v:.3f}" for k, v in win.items()))
    if flags:
        print("\nFLAGGED (non-learned baselines, D9; not a STOP):\n  " + "\n  ".join(flags))
    if stops:
        print("\nBUG-STOP:\n  " + "\n  ".join(stops[:30]))
        sys.exit(4)


def bounce_mask(tag):
    """(N, 17) True where any digit of the honest bounce sequence bounces at that window frame."""
    with np.load(os.path.join(C.DATA_DIR, f"{tag}_real_bounce.npz")) as z:
        B = z["B"]
    return B[:, :, C.WIN[0]:C.WIN[1] + 1].max(axis=1) > 0


EVENT_OFFSET = {"teleport": 0, "jitter": 0, "vchange": 1, "wrongrefl": 1}


def paired_winrates(Ss):
    """Share of pairs whose fake per-frame S1 exceeds the paired real's at the visible event frame
    (t* for teleport/jitter; t*+1 for vchange/wrongrefl, where the change first shows fully)."""
    out = {}
    for f, off in EVENT_OFFSET.items():
        real = Ss[("test", "real_bounce" if f == "wrongrefl" else "real_base")]["s1"]
        fake = Ss[("test", f)]
        j = fake["t_star"] + off - C.WIN[0]
        ok = j < real.shape[1]
        i = np.arange(len(j))[ok]
        out[f"{f}@t*+{off}"] = float((fake["s1"][i, j[ok]] > real[i, j[ok]]).mean())
    return out


def band(e):
    aucs = e["auc"].values()
    if min(aucs) < C.AUC_FAIL:
        return {"label": "FAIL", "fakes_below_0.75": [f for f, v in e["auc"].items() if v < C.AUC_FAIL]}
    if min(aucs) < C.AUC_PASS:
        return {"label": "INCONCLUSIVE (not PASS)",
                "fakes_below_0.90": [f for f, v in e["auc"].items() if v < C.AUC_PASS]}
    bad = [h for h in C.HARDNEGS if e["far"][h] > C.FAR_MAX]
    return {"label": "PARTIAL", "hardnegs_far_above_10pct": bad} if bad else {"label": "PASS"}


def print_tables(summary, loc, verdict, vkey):
    e = summary[vkey]
    print(f"\nVERDICT ({vkey}, mean over seeds): {verdict}")
    print("\n| Fake | AUC (mean ± std) | 95% CI | recall at tau |")
    print("|---|---|---|---|")
    for f in C.FAKES:
        print(f"| {f} | {e['auc'][f]:.3f} ± {e['auc_std'][f]:.3f} | "
              f"[{e['auc_ci95'][f][0]:.3f}, {e['auc_ci95'][f][1]:.3f}] | {e['recall_test'][f]:.3f} |")
    print("\n| Hard negative | FAR at tau (mean ± std) | 95% CI |")
    print("|---|---|---|")
    for h in (*C.HARDNEGS, "ordinary"):
        print(f"| {h} | {e['far'][h]:.3f} ± {e['far_std'][h]:.3f} | "
              f"[{e['far_ci95'][h][0]:.3f}, {e['far_ci95'][h][1]:.3f}] |")
    print("\nSecondary detectors (AUC per fake | FAR per hard negative | band):")
    print("| Detector | " + " | ".join(C.FAKES) + " | " + " | ".join(f"FAR {h}" for h in (*C.HARDNEGS, "ordinary"))
          + " | band |")
    print("|---" * (len(C.FAKES) + len(C.HARDNEGS) + 3) + "|")
    for key, e in summary.items():
        print(f"| {key} | " + " | ".join(f"{e['auc'][f]:.3f}" for f in C.FAKES) + " | "
              + " | ".join(f"{e['far'][h]:.3f}" for h in (*C.HARDNEGS, "ordinary"))
              + f" | {e['band']['label']} |")
    print("\nLocalization (S1 argmax within 1 frame of t*): "
          + ", ".join(f"{f} {v:.3f}" for f, v in loc.items()))


def plots(S, seeds, summary, prefix=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve
    s0 = seeds[0]
    colors = {"teleport": "C0", "vchange": "C1", "jitter": "C2", "wrongrefl": "C3",
              "occlusion": "C4", "cut": "C5", "pan": "C6", "ordinary": "C7"}

    # 1. ROC curves, S1-max and S2-max, all seeds
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, det in zip(axes, ("s1", "s2")):
        for f in C.FAKES:
            for i, s in enumerate(seeds):
                neg = S[s][("test", "real_bounce" if f == "wrongrefl" else "real_base")][det].max(1)
                pos = S[s][("test", f)][det].max(1)
                fpr, tpr, _ = roc_curve(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos])
                ax.plot(fpr, tpr, color=colors[f], alpha=0.8, lw=1.2,
                        label=f"{f} (AUC {summary[det + '-max']['auc'][f]:.3f})" if i == 0 else None)
        ax.plot([0, 1], [0, 1], "k:", lw=0.8)
        ax.set_title(f"{LABEL[det]} (max over time), {len(seeds)} seeds")
        ax.set_xlabel("false-positive rate (paired honest sequences)")
        ax.set_ylabel("true-positive rate (fakes)")
        ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(C.RESULTS, f"{prefix}roc.png"), dpi=90)
    plt.close(fig)

    # 2. score histograms with tau (verdict detector, seed 0)
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
    tau = float(np.quantile(np.concatenate([S[s0][("val", f)]["s1"].max(1) for f in C.FAKES]),
                            1 - C.TAU_CATCH))
    allv = np.concatenate([d["s1"].max(1) for k, d in S[s0].items() if k[0] == "test"])
    bins = np.logspace(np.log10(allv.min()), np.log10(allv.max()), 70)
    real = np.r_[S[s0][("test", "real_base")]["s1"].max(1), S[s0][("test", "real_bounce")]["s1"].max(1)]
    for ax, group in zip(axes, (C.FAKES, (*C.HARDNEGS, "ordinary"))):
        ax.hist(real, bins=bins, color="k", alpha=0.25, label="honest (paired reals)")
        for n in group:
            ax.hist(S[s0][("test", n)]["s1"].max(1), bins=bins, histtype="step", lw=1.5,
                    color=colors[n], label=n)
        ax.axvline(tau, color="r", ls="--", label=f"tau (val, catches 90% of fakes) = {tau:.4f}")
        ax.set_xscale("log")
        ax.set_ylabel("sequences")
        ax.legend(fontsize=8)
    axes[0].set_title(f"S1-max per sequence, seed {s0}: fakes (top), hard negatives (bottom)")
    axes[1].set_xlabel("S1-max (largest next-frame MSE in the sequence, log scale)")
    fig.tight_layout()
    fig.savefig(os.path.join(C.RESULTS, f"{prefix}hist_s1max.png"), dpi=90)
    plt.close(fig)

    # 3. event-aligned mean per-frame scores (seed 0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    rel = np.arange(-4, 6)
    for ax, det in zip(axes, ("s1", "s2")):
        for n in (*C.FAKES, *C.HARDNEGS):
            d = S[s0][("test", n)]
            j = d["t_star"][:, None] + rel[None, :] - C.WIN[0]
            ok = (j >= 0) & (j < d[det].shape[1])
            v = np.where(ok, np.take_along_axis(d[det], np.clip(j, 0, d[det].shape[1] - 1), 1), np.nan)
            ax.plot(rel, np.nanmedian(v, 0), "-o", ms=3, color=colors[n], label=n)
        hon = np.median(np.r_[S[s0][("test", "real_base")][det], S[s0][("test", "real_bounce")][det]])
        ax.axhline(hon, color="k", ls=":", label="honest median")
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_yscale("log")
        ax.set_xlabel("frame relative to event t*")
        ax.set_title(f"median per-frame {LABEL[det]}, seed {s0}")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(C.RESULTS, f"{prefix}event_aligned.png"), dpi=90)
    plt.close(fig)

    # 4. AUC by detector x fake (mean over seeds)
    fig, ax = plt.subplots(figsize=(10, 4))
    keys = [f"{d}-{a}" for d in DETECTORS for a in AGGS_OF.get(d, AGGS)]
    w = 0.2
    for i, f in enumerate(C.FAKES):
        ax.bar(np.arange(len(keys)) + (i - 1.5) * w, [summary[k]["auc"][f] for k in keys], w,
               yerr=[summary[k]["auc_std"][f] for k in keys], color=colors[f], label=f)
    ax.axhline(C.AUC_PASS, color="g", ls="--", lw=1, label="0.90 pass")
    ax.axhline(C.AUC_FAIL, color="r", ls="--", lw=1, label="0.75 fail")
    ax.axhline(0.5, color="k", ls=":", lw=1)
    ax.set_xticks(range(len(keys)), keys)
    ax.set_ylim(0.3, 1.01)
    ax.set_ylabel("ROC AUC (mean over seeds)")
    ax.set_title("AUC per detector and fake type (verdict detector: s1-max)")
    ax.legend(fontsize=8, ncol=3, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(C.RESULTS, f"{prefix}auc_bars.png"), dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    main()
