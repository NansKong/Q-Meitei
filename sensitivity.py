from rank import *

# Sensitivity check: lock validation-selected choices, vary training IDs and budget only.
from scipy.spatial.distance import cdist

d = json.loads(Path("locked.json").read_text())
train = []
for i in range(2):
    block = np.load("block%d.npz" % i)
    ok = block["t"] == np.arange(500)[:, None]
    a = block["f"]
    ids = np.arange(500)
    train.append(np.stack([a[ids, ok.argmax(1)], a[ids, (~ok).argmax(1)]], 1))
train = np.vstack(train)
_, te, m = dataset(0, [3, 4, 5])
# Use the same training-only scaler fit on the full unlabeled training input distribution?
# No: refit each time on pairs in the budget.
ii = cols["phonetic"]
res = {}


def fastscore(phi, n, lam):
    # Dual ridge on training pair differences, then primal projection for linear features
    b = phi[:n:2] - phi[1:n:2]
    coef = solve(b @ b.T + lam * np.eye(n // 2), np.ones(n // 2), assume_a="pos")
    return phi[n:] @ (b.T @ coef)


start = time.time()
for seed in range(5, 20):
    order = np.random.default_rng(888 + seed).permutation(1000)
    for N in [25, 50, 250]:
        n = 2 * N
        tr = train[order[:N]].reshape(n, 12)
        z = StandardScaler().fit(tr[:, ii]).transform(np.vstack([tr, te])[:, ii])
        x = np.arctan(z) * 0.15
        for k in ["linear", "poly", "rbf", "angle", "quantum"]:
            if k == "angle":
                p = fastscore(x / np.sqrt(2), n, 10)
            elif k == "linear":
                p = fastscore(z / np.sqrt(6), n, 10)
            else:
                s, l = d["phonetic_" + k]
                if k == "quantum":
                    psi = state(x)
                    K = (psi[:n] @ psi[:n].T) ** 2
                    B = K[:, ::2] - K[:, 1::2]
                    beta = solve(
                        B[::2] - B[1::2] + l * np.eye(N), np.ones(N), assume_a="pos"
                    )
                    coeff = np.column_stack([beta, -beta]).ravel()
                    W = psi[:n].T @ (coeff[:, None] * psi[:n])
                    p = ((psi[n:] @ W) * psi[n:]).sum(1)
                    if seed == 5:
                        assert np.allclose(
                            p, predict(km(z, n, k, s), n, [l])[:, 0], atol=1e-8
                        )
                else:
                    p = predict(km(z, n, k, s), n, [l])[:, 0]
            res.setdefault(k + str(n), []).append(score(p, m)[:, 0])
    if seed % 3 == 1:
        print("completed", seed, round(time.time() - start, 2))
np.savez("sensitivity.npz", **res)
with open("sensitivity.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "key",
            "top1",
            "sd",
            "delta_quantum_minus_method_pp",
            "lower",
            "upper",
            "quantum_seed_wins",
            "ties",
        ]
    )
    for k, v in res.items():
        h = np.array(v) == 1
        q = np.array(res["quantum" + re.search(r"\d+", k).group()]) == 1
        diff = (q * 1 - h * 1).mean(0)
        rng = np.random.default_rng(919)
        b = np.concatenate(
            [
                diff[
                    (
                        rng.integers(496, size=(250, 3, 496))
                        + np.arange(3)[None, :, None] * 496
                    ).reshape(250, -1)
                ].mean(1)
                for _ in range(20)
            ]
        )
        delta = q.sum(1) - h.sum(1)
        row = [
            k,
            round(h.mean(), 6),
            round(h.mean(1).std(ddof=1), 6),
            round(diff.mean() * 100, 4),
            *np.round(np.quantile(b, [0.025, 0.975]) * 100, 4),
            sum(delta > 0),
            sum(delta == 0),
        ]
        print(*row)
        w.writerow(row)
