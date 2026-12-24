#!/usr/bin/env python3
"""Three quantities recomputed from the stored records, added after the preprint.

  1. H4's registered contrast (distilled gap minus the mean standard-model gap) with its
     95% interval, which the as-run analysis did not report.
  2. Paired bootstrap intervals for ROC-area differences: final-step entropy against the
     monotonicity flag and against the violation count.
  3. Among non-monotone chains, the partial rank correlation of the largest entropy rise
     with correctness, controlling for the violation count.

2,000 problem-level percentile bootstrap draws, seed 0. Cells are resampled independently
for the H4 contrast. Needs numpy and scipy.

    python scripts/paper/paired_intervals.py [results-dir]
"""
import json, os, sys
import numpy as np
from scipy.stats import rankdata

STD = ["qwen7b", "mistral7b", "llama31-8b"]; DIST = "r1-distill-7b"
EPS, DRAWS = 0.01, 2000


def load(base, cell):
    seen, out = set(), []
    for line in open(os.path.join(base, cell, "records.jsonl")):
        try: r = json.loads(line)
        except ValueError: continue
        if r.get("status") == "ok" and r["index"] not in seen:
            seen.add(r["index"]); out.append(r)
    return out


def auc(score, y):
    rk, p = rankdata(score), y.sum()
    return (rk[y].sum() - p * (p + 1) / 2) / (p * (len(y) - p))


def ci(d):
    return np.nanpercentile(d, [2.5, 97.5])


def partial_rank(x, y, z):
    x, y, z = (rankdata(v) - (len(v) + 1) / 2 for v in (x, y, z))
    res = lambda u: u - z * (u @ z) / (z @ z)
    return np.corrcoef(res(x), res(y))[0, 1]


def main(base):
    print(f"{'cell':22}{'HN-flag':>9}{'95% CI':>18}{'HN-viol':>9}{'95% CI':>18}{'partial':>9}")
    for ds in ("gsm8k", "math500"):
        gaps, boot = {}, {}
        for model in STD + [DIST]:
            recs = load(base, f"{model}-{ds}")
            y = np.array([bool(r["correct"]) for r in recs])
            steps = [np.diff(r["trajectory"]) for r in recs]
            hn = -np.array([r["trajectory"][-1] for r in recs])
            viol = np.array([(s > EPS).sum() for s in steps], float)
            rise = np.array([max(s.max(), 0.0) for s in steps]); mono = viol == 0
            rng = np.random.default_rng(0); d1, d2, g = [], [], []
            for _ in range(DRAWS):
                i = rng.integers(0, len(y), len(y)); a = auc(hn[i], y[i]); m = mono[i]
                d1.append(a - auc(mono[i].astype(float), y[i])); d2.append(a - auc(-viol[i], y[i]))
                g.append(y[i][m].mean() - y[i][~m].mean() if m.any() else np.nan)
            a = auc(hn, y); f = lambda c: f"[{c[0]:+.3f}, {c[1]:+.3f}]"
            print(f"{model + '-' + ds:22}{a - auc(mono.astype(float), y):>+9.3f}{f(ci(d1)):>18}"
                  f"{a - auc(-viol, y):>+9.3f}{f(ci(d2)):>18}"
                  f"{partial_rank(rise[~mono], y[~mono], viol[~mono]):>+9.3f}")
            gaps[model] = y[mono].mean() - y[~mono].mean(); boot[model] = np.array(g)
        d = 100 * (boot[DIST] - np.mean([boot[m] for m in STD], axis=0)); c = ci(d)
        print(f"H4 {ds}: {100 * (gaps[DIST] - np.mean([gaps[m] for m in STD])):+.1f} "
              f"[{c[0]:+.1f}, {c[1]:+.1f}], {np.isnan(d).sum()} draws without a monotone chain")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results")
