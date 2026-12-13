"""Generator prior: every call to sample() draws a new random name generator.

No generator reproduces a malware family. The parameters (alphabet, length range, dictionary, number of words,
separator) are drawn at random for each training window, so that the detector has to learn what a set of names that
come from one generator looks like, and not the strings of a particular one."""
import os, glob, math
import numpy as np

LET = list("abcdefghijklmnopqrstuvwxyz"); DIG = list("0123456789")
CON = list("bcdfghjklmnpqrstvwxz"); VOW = list("aeiouy")
KINDS = ("chars", "hex", "syll", "dict", "pseudo", "perturb")
PRIOR = (0.22, 0.06, 0.12, 0.34, 0.16, 0.10)
_W = None


def vocab_words():
    """Alphabetic words of 3-10 letters from the vocabulary of bert-base-uncased (Hugging Face cache)."""
    from transformers import AutoTokenizer
    v = AutoTokenizer.from_pretrained("bert-base-uncased").get_vocab()
    return np.array([x for x in sorted(v, key=v.get) if x.isalpha() and x.isascii() and 3 <= len(x) <= 10])


def words():
    global _W
    if _W is None: _W = vocab_words()
    return _W


def _syll(rng, con, vow, k):
    return "".join(con[rng.integers(len(con))] + vow[rng.integers(len(vow))] for _ in range(k))


def sample(rng, benign, kinds=KINDS, prior=PRIOR):
    """Return (kind, f) where f(n) gives n names of one freshly drawn generator."""
    p = np.array([prior[KINDS.index(k)] for k in kinds]); kind = kinds[rng.choice(len(kinds), p=p / p.sum())]
    if kind == "chars":
        alpha = list(rng.choice(LET, rng.integers(8, 27), replace=False))
        if rng.random() < .3: alpha += list(rng.choice(DIG, rng.integers(2, 11), replace=False))
        lo = int(rng.integers(5, 19)); hi = lo + int(rng.integers(0, 11))
        f = lambda n: ["".join(rng.choice(alpha, rng.integers(lo, hi + 1))) for _ in range(n)]
    elif kind == "hex":
        L = [int(x) for x in rng.choice([8, 10, 12, 16, 20, 24, 32], rng.integers(1, 3), replace=False)]
        alpha = DIG + list("abcdef")
        f = lambda n: ["".join(rng.choice(alpha, L[rng.integers(len(L))])) for _ in range(n)]
    elif kind == "syll":
        con = list(rng.choice(CON, rng.integers(8, 21), replace=False)); vow = list(rng.choice(VOW, rng.integers(3, 7), replace=False))
        lo = int(rng.integers(3, 7)); hi = lo + int(rng.integers(0, 4)); tail = rng.random() < .5
        f = lambda n: [_syll(rng, con, vow, rng.integers(lo, hi + 1)) + (con[rng.integers(len(con))] if tail and rng.random() < .5 else "")
                       for _ in range(n)]
    elif kind in ("dict", "pseudo"):
        D = int(math.exp(rng.uniform(math.log(30), math.log(3000))))
        if kind == "dict":
            W = words(); a = int(rng.integers(3, 6)); b = int(rng.integers(6, 11))
            W = W[[a <= len(w) <= b for w in W]]; dic = list(rng.choice(W, min(D, len(W)), replace=False))
        else:
            dic = list({_syll(rng, CON, VOW, rng.integers(2, 5)) for _ in range(D)})
        klo = int(rng.integers(1, 4)); khi = klo + int(rng.integers(0 if klo > 1 else 1, 3))
        sep = "-" if rng.random() < .25 else ""; dg = rng.random() < .15
        f = lambda n: [(sep.join(dic[i] for i in rng.integers(0, len(dic), rng.integers(klo, khi + 1)))
                        + (str(rng.integers(0, 1000)) if dg else ""))[:63] for _ in range(n)]
    else:
        def f(n):
            out = []
            for _ in range(n):
                b = benign[rng.integers(len(benign))]; m = min(len(b), int(rng.integers(2, 6)))
                out.append(("".join(rng.choice(LET, m)) + b[m:])[:63])
            return out
    return kind, f


if __name__ == "__main__":
    r = np.random.default_rng(0)
    for _ in range(12):
        k, f = sample(r, ["google", "facebook", "wikipedia"])
        print(k, f(5))
