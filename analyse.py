#!/usr/bin/env python3
"""
Failure analysis for the Cholec80 tool-presence model.

Reads what train_tools.py wrote (preds.npy, truth.npy, test_rows.csv) and asks
five questions. Each one exists because a plausible-looking macro F1 can hide a
different problem, and the answers are what the README's analysis section is
actually made of.

    1. Where does each instrument fail, and in which direction?
    2. Is 0.5 the right threshold, or is the model well-ranked but badly cut?
    3. Does one held-out operation fail far worse than the others?
    4. When the model falsely says a tool is present, what is actually there?
    5. What do the worst mistakes look like?

Usage:
    python3 analyse.py --data /content/data --out ./analysis
"""

import argparse, csv, os, shutil
import numpy as np

TOOLS = ["Grasper", "Bipolar", "Hook", "Scissors", "Clipper", "Irrigator", "SpecimenBag"]


def prf(pred, truth):
    tp = int(((pred == 1) & (truth == 1)).sum())
    fp = int(((pred == 1) & (truth == 0)).sum())
    fn = int(((pred == 0) & (truth == 1)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f, tp, fp, fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder holding frames/")
    ap.add_argument("--preds", default="preds.npy")
    ap.add_argument("--truth", default="truth.npy")
    ap.add_argument("--rows", default="test_rows.csv")
    ap.add_argument("--out", default="./analysis")
    ap.add_argument("--top", type=int, default=12, help="frames to dump per failure kind")
    a = ap.parse_args()

    P = np.load(a.preds)
    Y = np.load(a.truth)
    with open(a.rows) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(P), "test_rows.csv and preds.npy disagree on length"
    os.makedirs(a.out, exist_ok=True)
    pred = (P > 0.5).astype(int)

    report = []
    def say(s=""):
        print(s)
        report.append(s)

    # ---- 1. per instrument, with the direction of the error -----------------
    say("1. PER INSTRUMENT, at threshold 0.5")
    say("%-13s %6s %6s %6s %8s %7s %7s %9s" %
        ("tool", "prec", "rec", "F1", "support", "FP", "FN", "prevalence"))
    f1s = []
    for j, t in enumerate(TOOLS):
        p, r, f, tp, fp, fn = prf(pred[:, j], Y[:, j])
        f1s.append(f)
        say("%-13s %6.3f %6.3f %6.3f %8d %7d %7d %8.1f%%" %
            (t, p, r, f, int(Y[:, j].sum()), fp, fn, 100.0 * Y[:, j].mean()))
    say("macro F1 %.3f" % float(np.mean(f1s)))
    say("Read the direction: FN >> FP means the model is too cautious about that")
    say("tool; FP >> FN means it is hallucinating it.")
    say()

    # ---- 2. is 0.5 the right cut? -----------------------------------------
    say("2. THRESHOLD")
    say("%-13s %8s %9s %9s" % ("tool", "best t", "F1 at .5", "F1 at best"))
    moved = []
    for j, t in enumerate(TOOLS):
        best, bt = -1.0, 0.5
        for th in np.arange(0.05, 0.96, 0.05):
            _, _, f, _, _, _ = prf((P[:, j] > th).astype(int), Y[:, j])
            if f > best:
                best, bt = f, th
        _, _, f50, _, _, _ = prf((P[:, j] > 0.5).astype(int), Y[:, j])
        say("%-13s %8.2f %9.3f %9.3f" % (t, bt, f50, best))
        if best - f50 > 0.05:
            moved.append(t)
    if moved:
        say("Gains above 0.05 for: %s" % ", ".join(moved))
        say("That means the model ranks those frames reasonably and the cut is wrong,")
        say("which is a different problem from not seeing the tool at all.")
    else:
        say("No tool gains much from re-thresholding; 0.5 is roughly right.")
    say()

    # ---- 3. per operation ---------------------------------------------------
    say("3. PER HELD-OUT OPERATION")
    vids = sorted({r["video"] for r in rows})
    idx = {v: np.array([i for i, r in enumerate(rows) if r["video"] == v]) for v in vids}
    say("%-12s %8s %9s" % ("video", "frames", "macro F1"))
    per_vid = {}
    for v in vids:
        k = idx[v]
        fs = [prf(pred[k, j], Y[k, j])[2] for j in range(len(TOOLS))]
        per_vid[v] = float(np.mean(fs))
        say("%-12s %8d %9.3f" % (v, len(k), per_vid[v]))
    spread = max(per_vid.values()) - min(per_vid.values())
    say("spread %.3f" % spread)
    if spread > 0.15:
        worst = min(per_vid, key=per_vid.get)
        say("%s is a clear outlier. Watch that video: lighting, camera, bleeding," % worst)
        say("smoke, or a tool used in an unusual way are the usual causes.")
    say()

    # ---- 4. what is actually there when it is wrong? ------------------------
    say("4. WHAT IS PRESENT WHEN THE MODEL FALSELY CLAIMS A TOOL")
    for j, t in enumerate(TOOLS):
        fpm = (pred[:, j] == 1) & (Y[:, j] == 0)
        if fpm.sum() < 5:
            continue
        others = []
        for k, u in enumerate(TOOLS):
            if k == j:
                continue
            share = Y[fpm, k].mean()
            if share > 0.25:
                others.append("%s %.0f%%" % (u, 100 * share))
        say("  %-13s %5d false positives; present instead: %s" %
            (t, int(fpm.sum()), ", ".join(others) if others else "nothing above 25%"))
    say("A tool that keeps appearing here is the one being mistaken for it.")
    say()

    # ---- 5. dump the worst frames ------------------------------------------
    say("5. WORST FRAMES -> %s" % a.out)
    for j, t in enumerate(TOOLS):
        fp_i = np.where((pred[:, j] == 1) & (Y[:, j] == 0))[0]
        fn_i = np.where((pred[:, j] == 0) & (Y[:, j] == 1))[0]
        fp_i = fp_i[np.argsort(-P[fp_i, j])][: a.top]     # most confident wrong yes
        fn_i = fn_i[np.argsort(P[fn_i, j])][: a.top]      # most confident wrong no
        for kind, ii in (("false_positive", fp_i), ("false_negative", fn_i)):
            if not len(ii):
                continue
            d = os.path.join(a.out, t, kind)
            os.makedirs(d, exist_ok=True)
            for n, i in enumerate(ii):
                src = os.path.join(a.data, rows[i]["path"])
                if os.path.exists(src):
                    dst = "%02d_p%.2f_%s_%s" % (n, P[i, j], rows[i]["video"],
                                                os.path.basename(rows[i]["path"]))
                    shutil.copy(src, os.path.join(d, dst))
        say("  %-13s %d FP, %d FN dumped" % (t, len(fp_i), len(fn_i)))

    say()
    say("Open the folders and LOOK at them. The filename carries the model's")
    say("confidence and the video it came from. Three or four frames usually")
    say("explain a whole row of the table.")

    with open(os.path.join(a.out, "report.txt"), "w") as f:
        f.write("\n".join(report) + "\n")
    print("\nwrote %s" % os.path.join(a.out, "report.txt"))


if __name__ == "__main__":
    main()
