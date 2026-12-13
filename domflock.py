"""DomFlock: the encoder reads all names of a host window in one sequence and scores every name and the window.

python domflock.py <ds> <variant> <seed> [folds]
variants: full    = DomFlock; infected training windows from known families and from the generator prior
          noprior = infected training windows from known families only
          noctx   = every name alone in training and in scoring (same encoder, no window context)
          prior   = no real family in training (benign names + generator prior); one model, all families scored
Scores are written to results/ctx/<ds>_<variant>_s<seed>_<fold>.npz"""
import sys, os, time, pickle
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D, gen as GN

ds, var, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
K = 5
FOLDS = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else list(range(K))
MP = "answerdotai/ModernBERT-base"
PER, NBEN = 3000, 60000                      # names per known family / benign names available for training
NAMES = int(os.environ.get("NAMES", 480000))  # name instances used in training
MS = (1, 2, 4, 8, 12, 16, 20, 24)            # window sizes in training
MSP = (.30, .10, .10, .10, .10, .10, .10, .10)
EVAL_M = (1, 5, 10, 20); EVAL_PI = (1.0, 0.5, 0.25)
WF, WB = 300, 2000                           # test windows per family and setting / benign windows per size
TOKB, LR, MAXTOK = 256 * 20, 3e-5, 24
DEV = "cuda"
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "results", "ctx"); os.makedirs(OUT, exist_ok=True)

d = pickle.load(open(os.path.join(ROOT, "data", f"{ds}_cache.pkl"), "rb"))
rng0 = np.random.default_rng(0)
ben = np.flatnonzero(d.y.values == 0); rng0.shuffle(ben)
nb = len(ben); b_tr, b_val, b_te = ben[:int(.6 * nb)], ben[int(.6 * nb):int(.7 * nb)], ben[int(.7 * nb):]
fams = sorted(set(d.fam) - {"benign"})
wl = [f for f in fams if f in D.WORDLIST]; rest = [f for f in fams if f not in D.WORDLIST]
order = wl + list(np.random.default_rng(1).permutation(rest)); fold = {f: i % K for i, f in enumerate(order)}
SIBLINGS = (("gameover", "goz", "newgoz", "zeus", "post", "p2p"), ("pykspa", "pykspa_v2_fake"))   # variants of one generator
for grp in SIBLINGS:                                         # variants are held out together
    g = [f for f in grp if f in fold]
    for f in g: fold[f] = fold[g[0]]
fam_idx = {f: np.flatnonzero(d.fam.values == f) for f in fams}
fam_pool = dict(fam_idx)
reg = d.reg.values
rng = np.random.default_rng(1000 + seed)

from transformers import AutoTokenizer, AutoModel
tok = AutoTokenizer.from_pretrained(MP)
CLS, SEP, PAD = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id
_tc = {}


def toks(names):
    new = [x for x in set(names) if x not in _tc]
    for i in range(0, len(new), 20000):
        part = new[i:i + 20000]
        for x, t in zip(part, tok(part, add_special_tokens=False)["input_ids"]): _tc[x] = t[:MAXTOK]
    return [_tc[x] for x in names]


def pack(wins):
    """wins: list of lists of names -> ids, mask, positions of the name read-outs, name mask."""
    T = [toks(w) for w in wins]
    L = max(1 + sum(len(t) + 1 for t in w) for w in T); M = max(len(w) for w in T)
    ids = torch.full((len(T), L), PAD); pos = torch.zeros((len(T), M), dtype=torch.long); nm = torch.zeros((len(T), M), dtype=torch.bool)
    for i, w in enumerate(T):
        seq = [CLS]
        for k, t in enumerate(w):
            seq += t + [SEP]; pos[i, k] = len(seq) - 1; nm[i, k] = True
        ids[i, :len(seq)] = torch.tensor(seq)
    return ids, (ids != PAD).long(), pos, nm


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = AutoModel.from_pretrained(MP); H = self.enc.config.hidden_size
        self.head = nn.Linear(H, 1); self.whead = nn.Linear(H, 1)        # name read-out, window read-out

    def forward(self, ids, am, pos):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = self.enc(input_ids=ids.to(DEV), attention_mask=am.to(DEV)).last_hidden_state
        h = h.float(); hn = h.gather(1, pos.to(DEV)[:, :, None].expand(-1, -1, h.shape[-1]))
        return self.head(hn)[:, :, 0], self.whead(h[:, 0])[:, 0]


def batches_of(wins, order_rng=None):
    """Token-budget batches of window indices (windows of similar length together)."""
    toks([x for w in wins for x in w])
    ln = np.array([1 + sum(len(_tc[x]) + 1 for x in w) for w in wins])
    o = np.argsort(ln, kind="stable"); out = []; i = 0
    while i < len(o):
        b = max(1, min(256, TOKB // int(ln[o[min(i + 255, len(o) - 1)]])))
        while b > 1 and ln[o[min(i + b - 1, len(o) - 1)]] * b > TOKB: b -= 1
        out.append(o[i:i + b]); i += b
    if order_rng is not None: out = [out[k] for k in order_rng.permutation(len(out))]
    return out


def make_training(known):
    kinds = GN.KINDS
    pool = {f: rng.permutation(fam_pool[f])[:PER] for f in known}; bt = rng.permutation(b_tr)[:NBEN]
    wins, labs, n = [], [], 0
    while n < NAMES:
        m = 1 if var == "noctx" else int(rng.choice(MS, p=MSP))
        if rng.random() < .5:
            w = list(reg[rng.choice(bt, m)]); y = [0] * m
        else:
            k = max(1, int(round(rng.uniform(.2, 1.0) * m)))
            use_prior = var in ("prior",) or (var != "noprior" and rng.random() < .5) or not known
            if use_prior: g = GN.sample(rng, reg[bt], kinds)[1](k)
            else: g = list(reg[rng.choice(pool[known[rng.integers(len(known))]], k)])
            w = g + list(reg[rng.choice(bt, m - k)]); y = [1] * k + [0] * (m - k)
            p = rng.permutation(m); w = [w[i] for i in p]; y = [y[i] for i in p]
        wins.append(w); labs.append(y); n += m
    return wins, labs


LOSSES = []


def train(wins, labs):
    torch.manual_seed(seed)
    net = Net().to(DEV); opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.01)
    bs = batches_of(wins, rng); steps = len(bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.06)
    net.train(); t0 = time.time()
    for st, b in enumerate(bs, 1):
        ids, am, pos, nm = pack([wins[i] for i in b])
        Y = torch.zeros(nm.shape)
        for r, i in enumerate(b): Y[r, :len(labs[i])] = torch.tensor(labs[i], dtype=torch.float32)
        lg, wl_ = net(ids, am, pos)
        loss = nn.functional.binary_cross_entropy_with_logits(lg[nm.to(DEV)], Y[nm].to(DEV))             + nn.functional.binary_cross_entropy_with_logits(wl_, (Y.sum(1) > 0).float().to(DEV))
        opt.zero_grad(); loss.backward(); opt.step(); sch.step(); LOSSES.append(float(loss))
        if st % 100 == 0:
            print("step", st, "/", steps, "loss", round(float(loss), 4), "sec", round(time.time() - t0),
                  "memGB", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), flush=True)
    return net


@torch.no_grad()
def score(net, wins):
    """Per-name logits (n_windows, m) and window logits (n_windows,). With noctx every name is scored alone and the
    window logit is not available (NaN)."""
    net.eval(); m = len(wins[0]); out = np.zeros((len(wins), m), dtype=np.float32); ho = np.full(len(wins), np.nan, dtype=np.float32)
    if var == "noctx":
        flat = [[x] for w in wins for x in w]; s = np.zeros(len(flat), dtype=np.float32)
        for b in batches_of(flat): s[b] = net(*pack([flat[i] for i in b])[:3])[0][:, 0].cpu().numpy()
        return s.reshape(len(wins), m), ho
    for b in batches_of(wins):
        a, h = net(*pack([wins[i] for i in b])[:3]); out[b] = a.cpu().numpy()[:, :m]; ho[b] = h.cpu().numpy()
    return out, ho


def eval_windows(held):
    """Fixed test windows (same for every seed and variant)."""
    r = np.random.default_rng(7); W = {}
    for m in EVAL_M:
        W[f"val_m{m}"] = (r.choice(b_val, (WB, m)), None); W[f"te_m{m}"] = (r.choice(b_te, (WB, m)), None)
    for f in held:
        for m in EVAL_M:
            for pi in EVAL_PI:
                if m == 1 and pi < 1: continue
                k = max(1, int(round(pi * m))); idx = np.zeros((WF, m), dtype=np.int64); lab = np.zeros((WF, m), dtype=bool)
                for i in range(WF):
                    a = np.r_[r.choice(fam_idx[f], k, replace=len(fam_idx[f]) < k), r.choice(b_te, m - k)]; y = np.r_[np.ones(k, bool), np.zeros(m - k, bool)]
                    p = r.permutation(m); idx[i], lab[i] = a[p], y[p]
                W[f"F_{f}_m{m}_p{int(pi * 100)}"] = (idx, lab)
    return W


def one(known, held, tag):
    t0 = time.time()
    wins, labs = make_training(known)
    net = train(wins, labs); sc = score
    t1 = time.time()
    res = {}
    if LOSSES: res["loss"] = np.array(LOSSES, dtype=np.float32); LOSSES.clear()
    for k, (idx, lab) in eval_windows(held).items():
        a, h = sc(net, [list(reg[row]) for row in idx])
        res[k] = np.clip(a, -60, 60).astype(np.float16); res["H" + k] = np.clip(h, -60, 60).astype(np.float16)
        if lab is not None: res["L" + k] = lab
    np.savez_compressed(os.path.join(OUT, f"{ds}_{var}_s{seed}_{tag}.npz"), **res)
    msg = []
    for m in (1, 10):
        t = np.quantile(res[f"val_m{m}"].astype(np.float32).ravel(), .99)
        rec = {f: float((res[f"F_{f}_m{m}_p100"].astype(np.float32) > t).mean()) for f in held}
        msg.append((m, round(float(np.mean(list(rec.values()))), 4), {f: round(v, 3) for f, v in rec.items()}))
    print(tag, "windows", len(wins), "train_s", round(t1 - t0), "eval_s", round(time.time() - t1), msg, flush=True)
    del net
    torch.cuda.empty_cache()


def main():
    if var == "prior":
        one([], fams, "all")
    else:
        for k in FOLDS:
            one([f for f in fams if fold[f] != k], [f for f in fams if fold[f] == k], f"f{k}")


if __name__ == "__main__":
    main()
