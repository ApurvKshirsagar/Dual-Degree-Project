# Dynamics of Feature Learning in ReLU Networks

Code for the Dual Degree Project of **Apurv Ravindra Kshirsagar** (CE22B042), IIT Madras,
under the guidance of **Prof. Harish G. Ramaswamy** (Wadhwani School of Data Science & AI).

The project asks how standard ReLU networks, trained end-to-end from random initialisation, learn hierarchical
features. Data come from complete, orthogonal, balanced oblique decision trees (COB-ODT) on the unit sphere, a
setting adopted from Banerjee et al. (ICLR 2025), so the true features (the tree's split directions) are known.

## Repository layout

| Folder | What it contains | Used for |
|---|---|---|
| [`01_initial_relu_experiments/`](01_initial_relu_experiments) | `relu_synthetic_experiments.ipynb`: first from-scratch implementation of the COB-ODT data generator, a ReLU MLP (PyTorch), the training loop, checkpointing and feature-alignment tracking | Initial exploration |
| [`02_relu_feature_learning/`](02_relu_feature_learning) | Shared library (`src/lib.py`, `src/experiments.py`) and 11 notebooks reproducing every Monte Carlo check, experiment and figure of the midterm report (Results 1–10) | Report and presentation figures |
| [`03_measured_training_trajectory/`](03_measured_training_trajectory) | Measured training trajectory of 1/2/3-hidden-layer networks (5 seeds each), event detection, per-neuron purification analysis and a standalone notebook | Training-trajectory figure of the presentation |

Each folder has its own README with details, runtimes and the exact settings used.

## Quick start

```bash
git clone https://github.com/ApurvKshirsagar/Dual-Degree-Project.git
cd Dual-Degree-Project
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

- **Report results:** open the notebooks in `02_relu_feature_learning/notebooks/` (each has a QUICK/FULL switch in its first cell).
- **Training trajectory:** open `03_measured_training_trajectory/training_trajectory.ipynb` and *Run All* (about 1.5 minutes on a CPU),
  or run `bash 03_measured_training_trajectory/run_all.sh` followed by `python 03_measured_training_trajectory/analyze_trajectory.py`.
  `03_measured_training_trajectory/trajectory_experiment.py` imports the shared library from `02_relu_feature_learning/src/`.
- **Initial experiments:** `01_initial_relu_experiments/relu_synthetic_experiments.ipynb` (needs PyTorch).

Everything in folders 02 and 03 is plain NumPy and runs on a laptop CPU. Figures and data are not stored in the
repository; the code writes them to each folder's `figures/` and `results/` when you run it.

## References

- Banerjee, P., Ramaswamy, H. G., Lorik, Y. M., & Lakshminarayanan, C. (2025). Deep networks learn features from local
  discontinuities in the label function. *ICLR 2025*.
- Layers as Lenses: Understanding feature learning via positive feedback in gated deep networks. Unpublished group draft, 2026.
