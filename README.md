<div align="center">

# BoundaryMass

**Boundary Mass in Feature Space as a Label-Budget Diagnostic for Representations**

Siming Zhang* · Zhehui Shen* · Shijie Chen · Yansen Yu · Hang Yu  
Shanghai University · *Equal contribution

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](#getting-started)
[![License](https://img.shields.io/badge/License-MIT-4C7A52?style=for-the-badge)](LICENSE)

[Paper](BoundaryMass.pdf) · [Getting Started](#getting-started) · [Usage](#usage) · [Results](#results) · [Citation](#citation)
</div>

**BoundaryMass** measures how much probability lies near a linear probe's decision boundary. It helps compare frozen representations that have similar predicted label budgets.

![BoundaryMass overview](figures/overview.png)

<a id="getting-started"></a>
## Getting Started

Run from the repository root with Python 3.10–3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
```

The [demo](demo.py) fits a logistic probe on the `probe_train` rows of the [example CSV](examples/toy_boundary_features.csv) and scores the `diagnostic` rows. It leaves the test split untouched.

<a id="usage"></a>
## Usage

### Score frozen features

Pass two feature matrices with the same number of columns and one label per training row. [`score_features`](utils/probe.py) fits both standardization and the probe on the training split. The default tube half-width is `max(0.05, quantile(abs(distance), 0.2))`.

```python
from utils.probe import score_features

scores = score_features(X_train, y_train, X_diag)
print(scores["hard_predicted"], scores["kernel_predicted"])
```

For a fixed binary head, use the signed distances directly. The features must be in the coordinate system of the fitted head.

```python
import numpy as np
from utils.boundary import estimate_boundary_mass

distances = (Z @ w + b) / np.linalg.norm(w)
hard = estimate_boundary_mass(distances, epsilon=0.1)
gaussian = estimate_boundary_mass(distances, epsilon=0.1, kernel="gaussian")
```

Both estimates divide by the smaller predicted-class fraction `beta`. With half-width `epsilon`, the hard estimate counts the fraction inside the tube and divides by `epsilon * beta`. The Gaussian estimate divides twice the estimated density at zero by `beta`. Both predicted classes must occur.

### Select a backbone

The paper's binary shortlist rule uses `kernel_label`, the Gaussian density at zero divided by the smaller **observed** class fraction. Supply diagnostic labels to compute it. Use the same task and candidate order for features and predicted budgets.

```python
from utils.probe import score_features, select_backbone

scores = [
    score_features(train, y_train, diag, y_diag)["kernel_label"]
    for train, diag in feature_pairs
]
index = select_backbone(predicted_budgets, scores)
```

The returned index picks the smaller boundary score among the two lowest predicted budgets. Budget predictions come from the caller's conventional diagnostics.

### Multiclass probes and training

For three or more classes, call `score_features(X_train, y_train, X_diag, y_diag)` with every training class represented in the diagnostic split. [OvR](utils/boundary.py) compares each class with its strongest rival. The interface score counts only the two highest logits per sample. The returned scores are `hard_ovr`, `soft_ovr`, `hard_interface` and `soft_interface`.

The [differentiable surrogate](utils/surrogate.py) requires PyTorch (`python -m pip install torch`). For a linear head with a bias, add the penalty to the training loss.

```python
from utils.surrogate import psieff_surrogate

penalty, per_class = psieff_surrogate(features, head.weight, head.bias)
loss = classification_loss + strength * penalty
```

<a id="results"></a>
## Results

In the [paper](BoundaryMass.pdf), stretching features along the boundary normal reduces boundary mass. Tangential stretching preserves it to first order.

![Boundary-normal pushforward mechanism](figures/mechanism.png)

On the paper's backbone selection tasks, applying the top-2 rule reduced mean regret from 0.058 to 0.030.

![Backbone selection](figures/backbone_selection.png)

<a id="citation"></a>
## 🎈 Citation

If you use this work, please cite our NeurIPS 2026 paper:

```bibtex
@inproceedings{zhang2026boundarymass,
  title     = {Boundary Mass in Feature Space as a Label-Budget Diagnostic for Representations},
  author    = {Siming Zhang and Zhehui Shen and Shijie Chen and Yansen Yu and Hang Yu},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## Acknowledgments

This work was supported by the National Key R&D Program of China (Grant No. 2025YFF0514701).

Code is distributed under the [MIT License](LICENSE). Contact: [Hang Yu](mailto:yuhang@shu.edu.cn).
