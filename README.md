# Q-Meitei

**Quantum Kernel Ranking for Cross-Script Word Retrieval in Low-Resource Languages**

How can a search system find the Meitei Mayek spelling of a word typed in Roman letters? Q-Meitei shortlists similar spellings and learns to rank the correct one above its closest rival. The implementation compares a six-qubit statevector simulation with classical kernels on the same inputs.

## Run the demo

Use Python 3.11 in a virtual environment. No GPU, model download or quantum account is required.

```sh
git clone https://github.com/NansKong/Q-Meitei.git
cd Q-Meitei
python -m pip install -r requirements.txt
python -X utf8 demo.py
python -X utf8 demo.py --query 12 --seed 7
python -m unittest -v
```

The demo creates synthetic spellings from a small character inventory and uses character counts as a stand-in for encoder embeddings. It trains on 160 pairs, evaluates 96 queries and prints the five highest-scoring candidates for one query. Select a query from 0 to 95. The strings are artificial and may not be valid words. The scores are ranking values, not probabilities.

## Research results

The [Manipuri study](reported/study.md) used a frozen [ManipuriGPT encoder](https://github.com/NansKong/ManipuriGPT-Foundational-Language-) and [Aksharantar](https://indicnlp.ai4bharat.org/aksharantar/) word pairs. These measurements come from the full experiment, independently of the synthetic demo.

| Method | Unique top-1 accuracy |
| --- | ---: |
| Simulated quantum kernel | 98.16% |
| Classical angle dot product | 98.10% |
| Linear kernel | 98.01% |
| Gaussian kernel | 97.96% |

Each of 1,488 queries had 496 candidate spellings. A shared filter retained 12 candidates. Seven correct answers missed the shortlist and counted as failures. Values average five training draws. In 15 further draws at 500 training examples the quantum lead over the angle control was 0.027 percentage points, with a paired 95% interval of −0.027 to +0.108. The evidence does not establish a quantum advantage.

[Results](reported/results.csv) · [Paired intervals](reported/paired.csv) · [Sensitivity](reported/sensitivity.csv) · [Validation grid](reported/validation.csv)

## Implementation

- `candidates.py` implements approximate romanization, feature extraction, shortlisting and exact simulation of two rotation layers separated by a controlled-NOT ring.
- `rank.py` fits ridge regression to differences between correct and rival feature maps. The selected circuit encodes each standardized input z as 0.15 × arctan(z) and squares the state overlap.
- `locked.json` records validation-selected hyperparameters. The spelling feature set combines embedding cosine similarity, character overlap, edit similarities with and without vowels, and agreement at the first and last characters.
- `audit.py`, `ablate.py` and `sensitivity.py` check rankings, remove individual components and vary the amount of training data.

## Full experiment prerequisites

The repository excludes word lists, individual embeddings, raw predictions and model weights. Exact reproduction requires the original prepared splits and pilot exclusion list. The public demo works without them.

For a research rerun, install PyTorch, Transformers, tokenizers and PyArrow in addition to the demo dependencies. Set `MANIPURIGPT_ROOT` to a local project containing `models/ManipuriGPT-135M-Base-v1.0` and `artifacts/training/meitei-lon/corpus/data/{train,validation,test}.parquet` with unit, text and native_form fields. Set `PILOT_WORDS` to a JSON list of split lists of excluded Romanized/native pairs. The study expects 1,000 training, 500 validation and 1,488 test pairs after filtering.

Run the commands below from the repository root in a separate working copy. The development step regenerates locked.json. Generated files can overwrite earlier runs.

```sh
python extract.py
python candidates.py
python rank.py dev
python rank.py test
python audit.py
python ablate.py
python sensitivity.py
```

The pilot SVM row in the study is historical and requires the earlier pilot artifacts. The included audit covers comparisons within the ranking experiment.

**Author** Rudrax Kongbrailatpam, Lovely Professional University
