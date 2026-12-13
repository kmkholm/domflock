"""Accumulation of the window scores of one host over successive windows, from the saved scores (no model needed).

python accumulate.py       -> results/accum_summary.json and a printed table

A host is represented by T windows of the same kind (same held-out family and share of generated names, or benign).
The statistic is the mean of the T window scores. Its threshold is the 99th percentile of the same statistic over
benign validation hosts, each made of T benign validation windows, so that 1 % of the benign hosts raise an alarm
after T windows. Hosts are formed by drawing T distinct windows at random from the scored windows of that kind.
"""
import os, sys, json, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from evaluate import WORDLIST, ROOT, topq

MS = (5, 10, 20); PS = (100, 50, 25); TS = (1, 2, 4, 8); NH = 2000


def hosts(x, T, n, rng):
    """n hosts, each the mean of T distinct windows of x"""
    if T == 1: return x.copy()
    idx = np.argsort(rng.random((n, len(x))), axis=1)[:, :T]; return x[idx].mean(1)


def win(z, k):
    """window scores: the window read-out, or the mean of the top quarter of the name scores where there is none"""
    h = z["H" + k].astype(np.float32)
    return h if np.isfinite(h).all() else topq(z[k].astype(np.float32))


def one(f):
    z = np.load(f); rng = np.random.default_rng(1234); out = {}; fa = {}
    fams = sorted({k[3:k.rindex("_m")] for k in z.files if k.startswith("HF_")})
    for m in MS:
        v = win(z, f"val_m{m}"); t = win(z, f"te_m{m}")
        for T in TS:
            th = np.quantile(hosts(v, T, NH, rng), .99); fa[(m, T)] = float(np.mean(hosts(t, T, NH, rng) > th))
            for fam in fams:
                for p in PS:
                    x = win(z, f"F_{fam}_m{m}_p{p}"); out[(fam, m, p, T)] = float(np.mean(hosts(x, T, 1000, rng) > th))
    return out, fa


def main():
    S = {}
    for ds in ("d1", "d2"):
        seeds = sorted({int(os.path.basename(f).split("_s")[1].split("_")[0]) for f in glob.glob(os.path.join(ROOT, "results", "ctx", f"{ds}_full_s*_f*.npz"))})
        per_seed = []; fas = []; used = []
        for s in seeds:
            fs = sorted(glob.glob(os.path.join(ROOT, "results", "ctx", f"{ds}_full_s{s}_f*.npz")))
            if len(fs) < 5: continue
            o = {}; fa = {}
            for f in fs:
                a, b = one(f); o.update(a)
                for k, v in b.items(): fa.setdefault(k, []).append(v)
            per_seed.append(o); fas.append({k: float(np.mean(v)) for k, v in fa.items()}); used.append(s)
        if not per_seed: continue
        fams = sorted({k[0] for k in per_seed[0]}); R = {"seeds": used, "all": {}, "wl": {}, "fa": {}}
        for m in MS:
            for T in TS:
                R["fa"][f"m{m}_T{T}"] = [float(np.mean([f[(m, T)] for f in fas])), float(np.std([f[(m, T)] for f in fas]))]
                for p in PS:
                    for grp, F in (("all", fams), ("wl", [f for f in fams if f in WORDLIST[ds]])):
                        v = [np.mean([o[(f, m, p, T)] for f in F]) for o in per_seed]; R[grp][f"m{m}_p{p}_T{T}"] = [float(np.mean(v)), float(np.std(v))]
        R["family"] = {f: {f"m{m}_p{p}_T{T}": float(np.mean([o[(f, m, p, T)] for o in per_seed])) for m in MS for p in PS for T in TS} for f in fams}
        S[ds] = R
        print(f"== {ds} seeds {used}: host recall after T windows (all families | wordlist-based)")
        for m in MS:
            for p in PS:
                print(f"m={m:2d} p={p:3d}  " + "  ".join(f"T{T} {R['all'][f'm{m}_p{p}_T{T}'][0]:.3f}" for T in TS) + "   |  " + "  ".join(f"T{T} {R['wl'][f'm{m}_p{p}_T{T}'][0]:.3f}" for T in TS))
        print("benign hosts with alarm:", {k: round(v[0], 4) for k, v in R["fa"].items()})
    # the variants (seed 0), with the same procedure
    for ds in ("d1", "d2"):
        if ds not in S: continue
        S[ds]["var"] = {}
        for var in ("full", "noprior", "noctx", "prior"):
            fs = sorted(glob.glob(os.path.join(ROOT, "results", "ctx", f"{ds}_{var}_s0_*.npz")))
            if len(fs) < (1 if var == "prior" else 5): continue
            o = {}
            for f in fs: o.update(one(f)[0])
            fams = sorted({k[0] for k in o})
            S[ds]["var"][var] = {grp: {f"m{m}_p{p}_T{T}": float(np.mean([o[(f, m, p, T)] for f in F])) for m in MS for p in PS for T in TS}
                                 for grp, F in (("all", fams), ("wl", [f for f in fams if f in WORDLIST[ds]]))}
            print(f"-- {ds} {var} (seed 0, {len(fams)} families)")
            for m in MS:
                for p in PS:
                    print(f"m={m:2d} p={p:3d}  " + "  ".join(f"T{T} {S[ds]['var'][var]['all'][f'm{m}_p{p}_T{T}']:.3f}" for T in TS) + "   |  " + "  ".join(f"T{T} {S[ds]['var'][var]['wl'][f'm{m}_p{p}_T{T}']:.3f}" for T in TS))
    json.dump(S, open(os.path.join(ROOT, "results", "accum_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
