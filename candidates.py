"""Generate candidate lists and simulate the six-qubit feature map."""

import os, sys, time, json, csv

os.environ.update(OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.metrics.pairwise import rbf_kernel
from pathlib import Path
from difflib import SequenceMatcher


# Exact real-valued statevector, qubit 0 least significant. Data re-upload after entanglement.
def state(x, ent=True):
    n, q = x.shape
    idx = np.arange(2**q)
    a = np.zeros((n, len(idx)))
    a[:, 0] = 1
    for layer in range(2):
        for j in range(q):
            u = idx[(idx >> j) & 1 == 0]
            v = u + (1 << j)
            c = np.cos(x[:, j : j + 1] / 2)
            s = np.sin(x[:, j : j + 1] / 2)
            a[:, u], a[:, v] = a[:, u] * c - a[:, v] * s, a[:, u] * s + a[:, v] * c
        if ent and layer == 0:
            for j in range(q):
                a = a[:, idx ^ (((idx >> j) & 1) << ((j + 1) % q))]
    assert np.allclose((a * a).sum(1), 1)
    return a


def roman(w):
    # Simple phonetic approximation, no fitted dictionary
    m = dict(
        zip(
            "ꯀꯁꯂꯃꯄꯅꯆꯇꯈꯉꯊꯋꯌꯍꯎꯏꯐꯑꯒꯓꯔꯕꯖꯗꯘꯙꯚꯛꯜꯝꯞꯟꯠꯡꯢꯣꯤꯥꯦꯧꯨꯩꯪ꯭",
            "k s l m p n ch t kh ng th w y h u i ph a g jh r b j d gh dh bh k l m p n t ng i o i a e ou u ei ng _".split(),
        )
    )
    return "".join(m.get(c, "") for c in w).replace("_", "")


from rapidfuzz import process, fuzz
from rapidfuzz.distance import Levenshtein as lev
import re


def stripv(s):
    return re.sub("[aeiou]", "", s)


def build(rows, a, b, seed):
    rng = np.random.default_rng(seed)
    x, y = zip(*rows)
    r = list(map(roman, y))
    n = len(x)
    # Shuffle columns before stable sorting to avoid true-target tie preference.
    perm = rng.permutation(n)
    sim = process.cdist(x, r, scorer=fuzz.ratio, workers=2)
    top = perm[np.argsort(-sim[:, perm], axis=1, kind="stable")[:, :12]]
    # Training only: make sure positives present, never inject during validation/test.
    if seed < 2:
        miss = ~(top == np.arange(n)[:, None]).any(1)
        top[miss, -1] = np.arange(n)[miss]
    u = np.repeat(np.arange(n), 12)
    v = top.ravel()
    out = []
    for i, j in zip(u, v):
        w, t = x[i], r[j]
        d = abs(a[i] - b[j])
        c = stripv(w)
        f = stripv(t)
        out.append(
            [
                a[i] @ b[j],
                d.sum(),
                d.max(),
                abs(np.log(len(w) / len(y[j]))),
                SequenceMatcher(None, w, t, autojunk=False).ratio(),
                abs(len(w) - len(t)),
                lev.normalized_similarity(w, t),
                lev.normalized_similarity(c, f),
                sim[i, j] / 100,
                float(w[:1] == t[:1]),
                float(w[-1:] == t[-1:]),
                abs(len(c) - len(f)),
            ]
        )
    return np.array(out).reshape(n, 12, -1), top


if __name__ == "__main__":
    parts = json.loads(Path("fresh.json").read_text(encoding="utf8"))
    emb = np.load("fresh.npz")
    a, b = map(normalize, [emb["a"], emb["b"]])
    assert list(map(len, parts)) == [1000, 500, 1488]
    rows = sum(parts, [])
    for j in range(6):
        sl = (
            slice(j * 500, (j + 1) * 500)
            if j < 3
            else slice(1500 + (j - 3) * 496, 1500 + (j - 2) * 496)
        )
        f, t = build(rows[sl], a[sl], b[sl], j)
        np.savez("block%d.npz" % j, f=f, t=t)
        print("saved", j, f.shape)
