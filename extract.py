import os, sys, time, json, random, re, unicodedata
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", OMP_NUM_THREADS="3", OPENBLAS_NUM_THREADS="2")
root = Path(os.environ["MANIPURIGPT_ROOT"])


start = time.time()
import torch, numpy as np

print(torch.__version__, torch.cuda.is_available(), flush=True)
from tokenizers import Tokenizer
from transformers import AutoModel
import pyarrow.parquet as pq

base = root / "models/ManipuriGPT-135M-Base-v1.0"
tok = Tokenizer.from_file(str(base / "tokenizer.json"))
tok.no_padding()
tok.no_truncation()
src = root / "artifacts/training/meitei-lon"
print(pq.read_table(src / "corpus/data/test.parquet").schema.names)
prior = sum(json.loads(Path(os.environ["PILOT_WORDS"]).read_text(encoding="utf8")), [])
xx, yy = map(set, zip(*prior))
parts = []
for split, n in [("train", 1000), ("validation", 500), ("test", 1500)]:
    t = pq.read_table(
        src / f"corpus/data/{split}.parquet", filters=[("unit", "=", "word")]
    ).to_pylist()
    random.Random(9061).shuffle(t)
    rows = []
    for d in t:
        x = unicodedata.normalize("NFC", d["text"].strip()).lower()
        y = unicodedata.normalize("NFC", d["native_form"] or "")
        if (
            x in xx
            or y in yy
            or not re.fullmatch("[a-z]{3,}", x)
            or not re.fullmatch("[\uabc0-\uabff]+", y)
        ):
            continue
        rows.append((x, y))
        xx.add(x)
        yy.add(y)
        if len(rows) == n:
            break
    print(split, len(rows))
    parts.append(rows)
corpora = {"fresh": parts}
device = "cuda" if torch.cuda.is_available() else "cpu"
model = (
    AutoModel.from_pretrained(
        str(base),
        local_files_only=True,
        dtype=torch.float16 if device == "cuda" else torch.float32,
    )
    .eval()
    .to(device)
)
print("parameters", sum(p.numel() for p in model.parameters()))


@torch.inference_mode()
def encode(texts):
    ids = [tok.encode(t, add_special_tokens=False).ids for t in texts]
    print(
        "lengths",
        np.percentile(list(map(len, ids)), [0, 50, 99, 100]),
        "unk1",
        sum(i.count(1) for i in ids) / sum(map(len, ids)),
    )
    out = []
    order = np.argsort(list(map(len, ids)))
    for i in range(0, len(ids), 16):
        batch = [ids[j][:256] for j in order[i : i + 16]]
        n = max(map(len, batch))
        x = torch.tensor([b + [0] * (n - len(b)) for b in batch], device=device)
        mask = (
            torch.arange(n, device=device)[None, :]
            < torch.tensor(list(map(len, batch)), device=device)[:, None]
        )
        h = model(
            input_ids=x, attention_mask=mask.long(), use_cache=False
        ).last_hidden_state.float()
        out.append(
            ((h * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True)).cpu().numpy()
        )
    a = np.vstack(out)[np.argsort(order)]
    assert np.isfinite(a).all()
    return a


for key, parts in corpora.items():
    rows = sum(parts, [])
    Path(key + ".json").write_text(
        json.dumps(parts, ensure_ascii=False), encoding="utf8"
    )
    a, b = map(encode, zip(*rows))
    np.savez(key + ".npz", a=a, b=b)
    print(
        "elapsed",
        time.time() - start,
        "GPU peak MiB",
        torch.cuda.max_memory_allocated() / 2**20,
    )
