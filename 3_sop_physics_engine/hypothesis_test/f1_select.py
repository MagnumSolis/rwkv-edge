"""F1 variant selection on the EXISTING test set (doc 18 §11), before the fresh set is scored.

    python3 f1_select.py      # reads results/metrics.json (core, 3 seeds); writes results/f1_selection.json

Rule (fixed before running): highest minimum-over-fakes seed-mean AUC; if two are within 0.005,
the simpler one wins, in the order a < c < b.
"""
import json
import os

import config as C

SIMPLICITY = ("f1a-max", "f1c-max", "f1b-max")


def main():
    with open(os.path.join(C.RESULTS, "metrics.json")) as f:
        m = json.load(f)
    assert (m["variant"], m["test_tag"], m["seeds"]) == ("core", "test", list(C.MODEL_SEEDS))
    mins = {k: min(m["summary"][k]["auc"].values()) for k in SIMPLICITY}
    best = max(mins.values())
    chosen = next(k for k in SIMPLICITY if mins[k] >= best - 0.005)
    out = {"rule": "max of min-over-fakes seed-mean AUC on the existing test set; ties within "
                   "0.005 -> simpler (a < c < b)",
           "min_auc": mins, "auc": {k: m["summary"][k]["auc"] for k in SIMPLICITY},
           "s1_max_min_auc": min(m["summary"]["s1-max"]["auc"].values()), "chosen": chosen}
    with open(os.path.join(C.RESULTS, "f1_selection.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
