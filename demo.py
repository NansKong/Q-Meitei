"""Run the published ranker on synthetic spelling pairs without model downloads."""

import argparse
from pathlib import Path
import json
import numpy as np
from sklearn.preprocessing import StandardScaler, normalize
from candidates import build, roman, state
from rank import km, predict, score, cols


def toy(seed, n=96):
    """Artificial symbol strings. These are not verified Manipuri vocabulary."""
    rng = np.random.default_rng(seed)
    letters = list("ꯀꯁꯂꯃꯄꯅꯆꯇꯈꯉꯊꯋꯌꯍꯔꯕꯗ")
    vowels = list("ꯤꯥꯦꯨꯣ")
    pairs = {}
    while len(pairs) < n:
        native = "".join(rng.choice(letters) + rng.choice(vowels) for _ in range(2))
        latin = roman(native)
        if rng.random() < 0.65:
            j = rng.integers(1, len(latin))
            latin = latin[:j] + rng.choice(list("aeiou")) + latin[j + 1 :]
        if native not in pairs.values():
            pairs[latin] = native
    rows = list(pairs.items())

    def counts(strings):
        return normalize(
            np.array(
                [[s.count(c) for c in "abcdefghijklmnopqrstuvwxyz"] for s in strings],
                dtype=float,
            )
        )

    a = counts(list(pairs))
    b = counts([roman(y) for _, y in rows])
    return rows, build(rows, a, b, seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--query", type=int, choices=range(96), metavar="0..95", default=0
    )
    args = parser.parse_args()
    print("SYNTHETIC DEMO | character counts stand in for ManipuriGPT embeddings")
    _, (f, t) = toy(0, 160)
    rows, (test, idx) = toy(2 + args.seed)
    ok = t == np.arange(len(t))[:, None]
    i = np.arange(len(t))
    tr = np.stack([f[i, ok.argmax(1)], f[i, (~ok).argmax(1)]], axis=1).reshape(-1, 12)
    ii = cols["phonetic"]
    z = (
        StandardScaler()
        .fit(tr[:, ii])
        .transform(np.vstack([tr, test.reshape(-1, 12)])[:, ii])
    )
    n = len(tr)
    gold = idx == np.arange(len(idx))[:, None]
    params = json.loads(Path(__file__).with_name("locked.json").read_text())
    for method in ["linear", "rbf", "quantum"]:
        scale, reg = params["phonetic_" + method]
        K = km(z, n, method, scale)
        p = predict(K, n, [reg])
        ranks = score(p, gold)
        print(
            f"{method:9} unique top-1: {(ranks==1).mean():.1%}  MRR: {(1/ranks).mean():.3f}"
        )
    j = args.query
    print(f"\nSynthetic query: {rows[j][0]}   reference: {rows[j][1]}")
    scores = p.reshape(-1, 12)[j]
    print("Quantum ranking (scores are not probabilities)")
    for k in np.argsort(-scores)[:5]:
        word = rows[idx[j, k]][1]
        print(f"{word}  {roman(word):12} {scores[k]:+.4f}")
    print("For measured study results see reported/study.md.")


if __name__ == "__main__":
    main()
