from candidates import *
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

threadpool_limits(2)
lams = [0.001, 0.01, 0.1, 1, 10]


def dataset(seed, blocks):
    train = []
    test = []
    masks = []
    for j in [0, 1] + blocks:
        d = np.load("block%d.npz" % j)
        x = d["f"]
        ok = d["t"] == np.arange(len(x))[:, None]
        if j <= 1:
            i = np.arange(len(x))
            train.append(np.stack([x[i, ok.argmax(1)], x[i, (~ok).argmax(1)]], axis=1))
        else:
            test.append(x)
            masks.append(ok)
    ix = np.random.default_rng(seed + 888).permutation(1000)[:250]
    return (
        np.vstack(train)[ix].reshape(-1, 12),
        np.vstack(test).reshape(-1, 12),
        np.vstack(masks),
    )


def km(z, n, kind, scale):
    if kind == "linear":
        return z @ z[:n].T / 6
    if kind == "poly":
        return (1 + scale * z @ z[:n].T / 6) ** 2
    if kind == "rbf":
        return rbf_kernel(z, z[:n], gamma=scale / 6)
    if kind == "fourier":
        a = np.hstack([np.sin(z * scale), np.cos(z * scale)])
        return a @ a[:n].T / 6
    theta = np.arctan(z) * scale
    if kind == "weighted":
        theta = theta * np.array([0.3, 1, 1, 1, 0.6, 0.6])
    a = state(theta, kind != "product")
    if kind == "projected":
        ind = np.arange(64)
        zsign = 1 - 2 * ((ind[:, None] >> np.arange(6)) & 1)
        exp = np.column_stack(
            [
                (a * a) @ zsign,
                (a * a) @ (zsign * np.roll(zsign, 1, axis=1)),
                *[(a * a[:, ind ^ (1 << k)]).sum(1) for k in range(6)],
            ]
        )
        return rbf_kernel(exp, exp[:n], gamma=0.25)
    return (a @ a[:n].T) ** 2


def predict(K, n, pen):
    # Dual of ridge regression on within-query differences of feature maps
    D = K[:, ::2] - K[:, 1::2]
    G = D[:n:2] - D[1:n:2]
    return np.column_stack(
        [
            D[n:] @ solve(G + l * np.eye(n // 2), np.ones(n // 2), assume_a="pos")
            for l in pen
        ]
    )


def score(p, m):
    s = p.reshape(len(m), 12, -1)
    gold = np.where(m[:, :, None], s, -np.inf).max(1)
    ahead = (s > gold[:, None, :] + 1e-9).sum(1)
    ties = (abs(s - gold[:, None, :]) <= 1e-9).sum(1)
    rank = np.where(m.any(1)[:, None], ahead + (ties + 1) / 2, np.inf)
    return rank


cols = {"original": [0, 1, 2, 3, 4, 5], "phonetic": [0, 4, 6, 7, 9, 10]}
grid = {
    "linear": [1],
    "poly": [0.1, 1, 5],
    "rbf": [0.03, 0.1, 0.3, 1, 3],
    "fourier": [0.2, 0.5, 1],
    "product": [0.2, 0.5, 1],
    "quantum": [0.15, 0.3, 0.5, 0.75, 1, 1.4],
    "projected": [0.3, 0.6, 1],
    "weighted": [0.3, 0.6, 1],
}


def run(dev):
    start = time.time()
    reg = {}
    if not dev:
        best = json.loads(Path("locked.json").read_text())
    for seed in range(5):
        tr, te, m = dataset(seed, [2] if dev else [3, 4, 5])
        n = len(tr)
        if seed == 0:
            print("shortlist coverage", m.any(1).mean())
        for name, ii in cols.items():
            z = StandardScaler().fit(tr[:, ii]).transform(np.vstack([tr, te])[:, ii])
            for kind, scales in grid.items():
                if kind == "weighted" and name == "original":
                    continue
                key = name + "_" + kind
                for scale in scales if dev else [best[key][0]]:
                    K = km(z, n, kind, scale)
                    pen = lams if dev else [best[key][1]]
                    ranks = score(predict(K, n, pen), m)
                    for j, l in enumerate(pen):
                        reg.setdefault((key, scale, l), []).append(ranks[:, j])
                    if kind == "quantum" and scale == 1 and dev:
                        reg.setdefault((name + "_fixed", 1, None), [])
            if not dev:
                scale, l = best[name + "_fixed"]
                reg.setdefault((name + "_fixed", scale, l), []).append(
                    score(predict(km(z, n, "quantum", scale), n, [l]), m)[:, 0]
                )
        print("seed", seed, "time", round(time.time() - start, 1))
    if dev:
        best = {}
        metric = {}
        with open("validation.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["method", "scale", "lambda", "top1", "mrr"])
            for (key, s, l), v in reg.items():
                if not v:
                    continue
                r = np.array(v)
                a = (r == 1).mean()
                b = (1 / r).mean()
                w.writerow([key, s, l, a, b])
                keys = [key] + (
                    [key.replace("_quantum", "_fixed")]
                    if key.endswith("_quantum") and s == 1
                    else []
                )
                for k in keys:
                    if (a, b) > metric.get(k, (-1, -1)):
                        metric[k] = (a, b)
                        best[k] = [s, l]
        Path("locked.json").write_text(json.dumps(best, indent=2))
        for k, v in metric.items():
            print(k, best[k], round(v[0], 4))
    else:
        result = {k: np.array(v) for (k, s, l), v in reg.items()}
        for j, tag in [(4, "rule"), (6, "edit"), (8, "shortlist")]:
            result[tag] = np.tile(score(te[:, j], m).T, (5, 1))
        np.savez("ranks.npz", **result)
        with open("results.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                ["method", "top1", "seed_sd", "mrr", "top5", "pool1", "pool2", "pool3"]
            )
            for k, v in result.items():
                h = v == 1
                w.writerow(
                    [
                        k,
                        h.mean(),
                        h.mean(1).std(ddof=1),
                        (1 / v).mean(),
                        (v <= 5).mean(),
                        *h.reshape(5, 3, 496).mean((0, 2)),
                    ]
                )
                print(k, round(h.mean(), 5))


if __name__ == "__main__":
    run(sys.argv[1] == "dev")
