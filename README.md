# Reproduction of arXiv:2505.22454

Depth-based matrix classification for the HHL quantum algorithm.

This repository rebuilds the empirical pipeline of *Depth-Based Matrix Classification
for the HHL Quantum Algorithm* (Danza, Lopez Alarcon, Merkel) with the
`qiskit==0.42.1` linear-solver implementation that the paper used, and re-measures
its quantitative claims at a scale that fits a single 20-core machine.

## What is measured

| Stage | Claim | Paper |
| --- | --- | --- |
| `ideal` | HHL circuit depth for ideal diagonal matrices vs matrix size | Fig. 1, 1.4e7 gates at 128x128 |
| `depth` | Depth vs condition number and sparsity on random Hermitian matrices | Fig. 4, Fig. 5 |
| `classify` | MLP accuracy/F1/recall/specificity per feature set | Table II, Table III |
| `iris` | Generic classifiers transferred to iris-derived matrices | Table IV |
| `iris_like` | Classifiers retrained on an iris-matched distribution | Table V |

## Pipeline

`hhlrepro.matrices` generates random Hermitian matrices with at most `s`
non-zeros per row, normalises them to unit spectral norm, and keeps samples with
condition number below 1000. `hhlrepro.hhl` builds the `HHL` circuit and
decomposes every gate until no gate carries a definition, which is the paper's
full-depth measurement. `hhlrepro.features` extracts the structure, value,
diagonal and condition-number features of the appendix. `hhlrepro.classifiers`
trains the five-layer 512/256x4 ReLU MLP with SGD, momentum 0.9, initial learning
rate 0.01 and adaptive decay. `hhlrepro.pipeline` caches each measured depth set
so every experiment branch reuses identical data.

All compute runs inside the molab sandbox. `scripts/molab_run.py` sends the
current commit to the sandbox and streams back the run log; it performs no
numerical work locally.

## Running

```sh
python scripts/molab_run.py
```

The behaviour of a run is set by `repro_config.json`, which is part of the
committed tree and therefore part of every experiment branch.

## Environment

`python3.11`, `qiskit==0.42.1`, `numpy<2`, `scipy<1.14`, `scikit-learn`,
`pandas`, `matplotlib`.
