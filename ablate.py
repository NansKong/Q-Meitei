from rank import *

# Fixed controls. Keep the same scale and ridge strength, vary gates or remove GPT.
locked = json.loads(Path("locked.json").read_text())
s, l = locked["phonetic_quantum"]
out = {}
for seed in range(5):
    tr, te, m = dataset(seed, [3, 4, 5])
    n = len(tr)
    ii = cols["phonetic"]
    z = StandardScaler().fit(tr[:, ii]).transform(np.vstack([tr, te])[:, ii])
    for tag in ["control", "noGPT", "noEntanglement", "classicalAngle"]:
        u = z.copy()
        if tag == "noGPT":
            u[:, 0] = 0
        if tag == "classicalAngle":
            # small angle fidelity is constant minus squared angular distance / 2 up to scaling
            theta = s * np.arctan(u)
            K = 0.5 * theta @ theta[:n].T
        else:
            K = km(u, n, "product" if tag == "noEntanglement" else "quantum", s)
        out.setdefault(tag, []).append(score(predict(K, n, [l]), m)[:, 0])
np.savez("ablations.npz", **out)
for k, v in out.items():
    print(k, np.mean(np.array(v) == 1))
