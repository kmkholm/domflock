"""Aggregate results/ctx into results/summary.json. Thresholds: 99th percentile of benign validation windows of the same
size (1 % false alarms), fixed per fold and model before the held-out families are scored.

name   : share of generated names of the held-out family above the name threshold
cofp   : share of benign names inside infected windows above the name threshold
host   : share of infected windows above the window threshold (window read-out; without it, mean of the top quarter
         of the name scores)
auc    : area under the ROC curve, infected windows of the family against benign test windows
"""
import sys, os, re, glob, json
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
EVAL_M = (1, 5, 10, 20); EVAL_PI = (100, 50, 25)
KEYS = [(m, p) for m in EVAL_M for p in EVAL_PI if not (m == 1 and p < 100)]
WORDLIST = {"d1": ("gozi", "matsnu", "nymaim", "suppobox"), "d2": ("matsnu", "suppobox")}
VARS = ("full", "noprior", "noctx", "prior")


def topq(a):
    return np.sort(a, 1)[:, -max(1, a.shape[1] // 4):].mean(1)


def hs(z, k):
    h = z["H" + k].astype(np.float32) if "H" + k in z.files else None
    return topq(z[k].astype(np.float32)) if h is None or not np.isfinite(h).all() else h


def files(ds, var, seed):
    return sorted(glob.glob(os.path.join(ROOT, "results", "ctx", f"{ds}_{var}_s{seed}_*.npz")))


def load(ds, var, seed):
    out, fa = {}, {m: [] for m in EVAL_M}
    for f in files(ds, var, seed):
        z = np.load(f)
        for m in EVAL_M:
            v = z[f"val_m{m}"].astype(np.float32); t = z[f"te_m{m}"].astype(np.float32)
            tn = np.quantile(v.ravel(), .99); th = np.quantile(hs(z, f"val_m{m}"), .99); ht = hs(z, f"te_m{m}")
            th2 = np.quantile(hs(z, f"val_m{m}"), .999)                    # stricter operating point: 0.1 % of the validation windows
            fa[m].append((float((t > tn).mean()), float((ht > th).mean()), float((ht > th2).mean())))
            for k in z.files:
                mt = re.match(rf"F_(.+)_m{m}_p(\d+)$", k)
                if not mt: continue
                fam, pi = mt.group(1), int(mt.group(2)); s = z[k].astype(np.float32); lab = z["L" + k]; h = hs(z, k)
                out.setdefault(fam, {})[(m, pi)] = dict(
                    name=float((s[lab] > tn).mean()), cofp=float((s[~lab] > tn).mean()) if (~lab).any() else float("nan"),
                    host=float((h > th).mean()), host2=float((h > th2).mean()), auc=float(roc_auc_score(np.r_[np.zeros(len(ht)), np.ones(len(h))], np.r_[ht, h])),
                    nauc=float(roc_auc_score(np.r_[np.zeros(t.size), np.ones(int(lab.sum()))], np.r_[t.ravel(), s[lab]])))
    return out, {m: tuple(np.mean(v, 0)) for m, v in fa.items() if v}


def ms(v):
    v = [x for x in v if x == x]
    return [float(np.mean(v)), float(np.std(v)), len(v)] if v else [None, None, 0]


def summarise(ds, var, seeds):
    per_seed, fas = [], []
    for s in seeds:
        o, fa = load(ds, var, s)
        if o: per_seed.append(o); fas.append(fa)
    if not per_seed: return None
    fams = sorted(per_seed[0]); wl = [f for f in fams if f in WORDLIST[ds]]; nw = [f for f in fams if f not in WORDLIST[ds]]
    R = {"n_seeds": len(per_seed), "families": fams, "n_folds_seed0": len(files(ds, var, seeds[0]))}
    for grp, F in (("all", fams), ("wl", wl), ("nonwl", nw)):
        R[grp] = {}
        for (m, p) in KEYS:
            R[grp][f"m{m}_p{p}"] = {met: ms([np.nanmean([o[f][(m, p)][met] for f in F if f in o]) for o in per_seed])
                                    for met in ("name", "cofp", "host", "host2", "auc", "nauc")}
    R["fa"] = {f"m{m}": {"name": ms([fa[m][0] for fa in fas]), "host": ms([fa[m][1] for fa in fas]), "host2": ms([fa[m][2] for fa in fas])} for m in EVAL_M}
    R["family"] = {f: {f"m{m}_p{p}": {met: ms([o[f][(m, p)][met] for o in per_seed if f in o]) for met in ("name", "host", "cofp", "auc")}
                       for (m, p) in KEYS} for f in fams}
    return R


def main():
    S = {}
    for ds in ("d1", "d2"):
        S[ds] = {}
        for var in VARS:
            seeds = [s for s in (0, 1, 2) if len(files(ds, var, s)) >= (1 if var == "prior" else 5)]
            if seeds:
                r = summarise(ds, var, seeds)
                if r: r["seeds"] = seeds; S[ds][var] = r
    json.dump(S, open(os.path.join(ROOT, "results", "summary.json"), "w"), indent=1)
    for ds in S:
        for grp in ("all", "wl", "nonwl"):
            print(f"== {ds} [{grp}]  host recall | name recall | co-FP   (variants: {', '.join(f'{v}(n={S[ds][v]['n_seeds']})' for v in S[ds])})")
            for (m, p) in KEYS:
                row = []
                for v in S[ds]:
                    c = S[ds][v][grp][f"m{m}_p{p}"]
                    row.append(f"{v}: {c['host'][0]:.3f}+-{c['host'][1]:.3f} | {c['name'][0]:.3f} | " + ("  -  " if c['cofp'][0] is None else f"{c['cofp'][0]:.3f}"))
                print(f"m={m:2d} pi={p:3d}  " + "   ".join(row))
        print(f"== {ds} benign test false alarms (name, host): " + "  ".join(
            f"{v}: " + " ".join(f"m{m} {S[ds][v]['fa'][f'm{m}']['name'][0]:.4f}/{S[ds][v]['fa'][f'm{m}']['host'][0]:.4f}" for m in EVAL_M) for v in S[ds]))
    if len(sys.argv) > 2:
        ds, v = sys.argv[1], sys.argv[2]
        for f, dct in S[ds][v]["family"].items():
            print(f"{f:24s}" + " ".join(f"{k}:{c['name'][0]:.2f}/{c['host'][0]:.2f}" for k, c in dct.items() if k in ("m1_p100", "m5_p100", "m10_p100", "m10_p50", "m10_p25", "m20_p100", "m20_p25")))


if __name__ == "__main__":
    main()
