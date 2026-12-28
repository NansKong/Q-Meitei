from rank import *

r = {**np.load("ranks.npz")}
assert all(x.shape == (5, 1488) and not np.isnan(x).any() for x in r.values())
print("all rankings checked")
for k in r:
    print(k, round(100 * (r[k] == 1).mean(), 3))
# Query bootstrap within each candidate pool, keep five fits paired. Conditional on fixed pools.
pairs = [
    ("original_quantum", "original_fixed"),
    ("phonetic_quantum", "phonetic_fixed"),
    ("phonetic_quantum", "original_quantum"),
] + [
    ("phonetic_quantum", "phonetic_" + k)
    for k in ["linear", "rbf", "poly", "fourier", "product", "weighted", "projected"]
]
rng = np.random.default_rng(4432)
h = {k: (v == 1).mean(0) for k, v in r.items()}
d = np.stack([h[i] - h[j] for i, j in pairs], axis=1)
boots = []
for _ in range(50):
    ix = (
        rng.integers(496, size=(100, 3, 496)) + np.arange(3)[None, :, None] * 496
    ).reshape(100, -1)
    boots.append(d[ix].mean(1) * 100)
bounds = np.quantile(np.vstack(boots), [0.025, 0.975], axis=0)
with open("paired.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "against", "delta_pp", "lower", "upper"])
    for i, (x, y) in enumerate(pairs):
        v = [x, y, round(d[:, i].mean() * 100, 4), *np.round(bounds[:, i], 4)]
        w.writerow(v)
        print(*v)
# Circuit diagnostics on training sets
tr, _, _ = dataset(0, [2])
z = StandardScaler().fit_transform(tr[:, cols["phonetic"]])
for scale in [1, 0.15]:
    K = km(z, 500, "quantum", scale)
    assert np.allclose(np.diag(K), 1) and np.linalg.eigvalsh(K).min() > -1e-8
    print(
        "scale",
        scale,
        "median off-diagonal fidelity",
        np.median(K[np.triu_indices(500, 1)]),
    )
