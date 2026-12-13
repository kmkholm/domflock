"""Load the two DGA datasets as (label string, family, registered label, suffix).

D1 = data/chrmor_dga_domains_full.csv (DGA_domains_dataset of Cucchiarelli et al.).
D2 = data/argencon.csv.gz (dga-detection dataset of Catania et al.).
The generated part of a name is the registered label (second-level label under the public suffix), or the
leftmost label for dynamic-DNS style names whose suffix is a provider domain (e.g. corebot under ddns.net).
"""
import os, functools
import numpy as np, pandas as pd
import tldextract

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
_ext = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)   # bundled snapshot, no download
DDNS = {"ddns.net", "no-ip.biz", "dyndns.org", "duckdns.org", "hopto.org", "zapto.org", "servebeer.com"}


def split(name):
    name = str(name).strip().lower().rstrip(".")
    e = _ext(name)
    reg = e.domain or name.split(".")[0]
    sub = e.subdomain
    host = (e.domain + "." + e.suffix) if e.suffix else e.domain
    if host in DDNS and sub:                       # generated label sits left of the provider domain
        reg = sub.split(".")[0]
    return reg, e.suffix or ""


@functools.lru_cache(None)
def load(ds, min_family=500, cap=20000, seed=0):
    rng = np.random.default_rng(seed)
    if ds == "d1":
        d = pd.read_csv(os.path.join(DATA, "chrmor_dga_domains_full.csv"), header=None, names=["cls", "fam", "dom"])
        d["fam"] = np.where(d.cls == "legit", "benign", d.fam)
    elif ds == "d2":
        d = pd.read_csv(os.path.join(DATA, "argencon.csv.gz"), usecols=["domain", "label"], dtype=str)
        d = d.rename(columns={"domain": "dom"})
        d["fam"] = np.where(d.label.str.startswith("normal"), "benign", d.label.str.replace("dga.", "", regex=False))
        d["fam"] = d.fam.str.replace("/", "_", regex=False)
    else:
        raise ValueError(ds)
    d = d.dropna(subset=["dom"]).drop_duplicates("dom")
    parts = [g if len(g) <= cap else g.sample(cap, random_state=int(rng.integers(1 << 30))) for _, g in d.groupby("fam")
             if f_ok(g, min_family)]
    ben = d[d.fam == "benign"]
    parts = [p for p in parts if p.fam.iloc[0] != "benign"] + [ben.sample(min(len(ben), 200000), random_state=seed)]
    d = pd.concat(parts, ignore_index=True)
    rs = [split(x) for x in d.dom.values]
    d["reg"] = [r for r, _ in rs]
    d["suf"] = [s for _, s in rs]
    d = d[d.reg.str.len() > 0].drop_duplicates(["fam", "reg"]).reset_index(drop=True)
    d["y"] = (d.fam != "benign").astype(int)
    return d


def f_ok(g, m):
    return g.fam.iloc[0] == "benign" or len(g) >= m


WORDLIST = {"matsnu", "suppobox", "gozi", "nymaim", "pykspa_v2_fake", "pykspa_v2_real", "volatile", "bamital"}
