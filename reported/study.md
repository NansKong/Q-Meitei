# Q-Meitei | What changed the ranking?

The six-qubit simulation reached **98.16%** unique first-place accuracy. Smaller rotations, training against difficult rivals and explicit spelling cues improved the ranker. The small lead over the strongest classical controls was inconclusive.

## Main experiment

For each of 1,488 new Romanized Manipuri words, the system retrieved one Meitei Mayek spelling from a pool of 496. The shared spelling filter returned 12 candidates. Seven correct targets missed the shortlist and count as errors. Scores average five draws of 250 positive and 250 negative examples. A separate 500-word set determined model settings.

| Model or change | Correct at rank 1 |
|---|---:|
| Original pilot quantum classifier reapplied to new shortlists | 88.56% |
| Pairwise ranking, original features, full angle scale | 92.58% |
| Pairwise ranking, original features, reduced angle scale | 95.69% |
| Spelling features, full angle scale | 95.67% |
| Spelling features, tuned linear or polynomial kernel | 98.01% |
| Spelling features, tuned Gaussian kernel | 97.96% |
| Spelling features, classical angle dot product | 98.10% |
| Spelling features, reduced angle scale, no entangling gates | 98.06% |
| Spelling features, reduced angle scale, no model cosine | 97.98% |
| Spelling features, reduced angle scale, six-qubit simulation | **98.16%** |

The pilot comparison changes several things at once. Within the new ranking setup, tuning the angle scale and ridge penalty with the same spelling features improved accuracy by **2.49 percentage points** (paired 95% interval +1.72 to +3.29). Relative to the tuned linear model, the difference was **+0.15 points** (−0.15 to +0.47).

The selected circuit rotates each qubit by 0.15 × arctan(z), with z standardized on training data. In the first training draw, median off-diagonal fidelity increased from 0.068 to 0.939. The circuit treated examples as more similar, and a simple classical dot product on the transformed angles reproduced nearly all of the benefit.

## Sensitivity to training data

The table uses 15 additional draws on the same test queries, with fixed hyperparameters. Each query supplies one correct and one incorrect example. The 500 validation words are additional supervision.

| Training examples | Quantum | Classical angle | Polynomial | Gaussian |
|---:|---:|---:|---:|---:|
| 50 | 98.091% | 98.020% | 98.087% | 98.087% |
| 100 | 98.127% | 98.065% | 98.087% | 98.051% |
| 500 | 98.127% | 98.100% | 98.042% | 98.015% |

At 500 examples the quantum model won six draws and tied nine against the angle control. The gap was +0.027 points (−0.027 to +0.108), equivalent to 0.4 extra correct words per 1,488-query run. Intervals use 5,000 paired resamples of queries within fixed candidate pools. These are exploratory comparisons.

## Research conclusion

The main result is improved Manipuri spelling retrieval under a matched ranking protocol. A quantum-specific benefit remains unproven. The next independent evaluation should use native-reviewed ambiguous spellings and multiple valid targets, with the angle baseline and the circuit settings frozen before evaluation. The experiment used a simulator and does not test hardware speed or sentence understanding.
