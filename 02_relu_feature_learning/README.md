# Dynamics of Feature Learning in ReLU Networks: reproducibility notebooks

Part of the [Dual-Degree-Project](../README.md) repository. Code accompanying the Dual Degree Project midterm report **"Dynamics of Feature Learning: From Gated Lenses to ReLU Networks"** (Apurv Ravindra Kshirsagar, CE22B042, IIT Madras; guide: Prof. Harish G. Ramaswamy).

Every Monte Carlo check, experiment and figure of Part 2 of the report (ReLU networks) can be regenerated from the notebooks in `notebooks/`. Everything is plain NumPy and runs on a laptop CPU.

## Repository layout

```
├── src/
│   ├── lib.py            # tree, data, bias-free ReLU network, backpropagation, Adam / AdamW
│   └── experiments.py    # shared helpers: GD runs, purification attribution, coupling matrices, AUC
├── notebooks/            # 11 notebooks, one per part of the report (run in any order, except 03 after 02)
├── figures/              # figures written by the notebooks (not tracked by git)
├── results/              # intermediate results written by the notebooks (not tracked by git)
├── requirements.txt
└── README.md
```

## What each notebook reproduces

| Notebook | Report content | Full-mode runtime |
|---|---|---|
| `01_data_and_sanity_checks` | Sec. 7.2, 7.4: orthonormal tree, leaf balance, 61% linear baseline, reflection check, random alignment baseline, initial output scale | < 1 min |
| `02_label_statistics_monte_carlo` | Results 1, 2, 7; worked example (Sec. 8.1); Fig. `fig_Q`; table of Sec. 8.6 | ~ 1 min |
| `03_own_lens_monte_carlo` | Results 3, 4; Monte Carlo table of Sec. 8.2; constant λ and gradient check (Sec. 8.6) | ~ 2 min |
| `04_growth_rates` | Growth-rate derivation (App. A.8), Results 5–6; table of Sec. 9.2; Fig. `fig_rates2` and its presentation version `fig_rates2_slide` | ~ 8 min |
| `05_two_phases` | Sec. 9.3; Figs. `fig_phases`, `fig_capture` (and optionally `fig_long1`) | ~ 15 min |
| `06_purification` | Sec. 9.4: four-part attribution (Fig. `fig_attrib`), dose-response test, conjunction-lens Monte Carlo | ~ 10 min |
| `07_standard_training_and_depth` | Sec. 9.1, 9.5: multi-seed baseline, capture order, depth sweep; Fig. `fig_adam` | ~ 10 min |
| `08_coupling_and_causal_depth_test` | Sec. 9.6: coupling test, causal test of depth; Figs. `fig_lambda`, `fig_causal` | ~ 15 min |
| `09_spurious_directions` | Sec. 9.7: weight decay and spurious components; Fig. `fig_spur`; the Adam weight-decay pitfall | ~ 2 min |
| `10_robustness_depth5_and_nonorthogonal` | Sec. 9.8: d = 200, depth-5 trees (Fig. `fig_D5long`), non-orthogonal trees | ~ 15–30 min |
| `11_prediction_from_initialisation` | Sec. 9.9: near-tie winner, predictability horizon, AUC table; Fig. `fig_pred` | ~ 15 min |

Runtimes were measured on a single CPU core; your laptop may differ.

**QUICK vs FULL.** Each notebook has a switch in its first code cell:

* `QUICK = True` (default): a fast check that the notebook runs, using smaller data and fewer seeds. The numbers will **not** match the report.
* `QUICK = False`: the report's settings. Each notebook lists the report's numbers next to the code for comparison.

**Verification status.** All 11 notebooks were executed end to end in QUICK mode. Notebooks 02, 03, 04 (first two settings) and 09 were also executed in FULL mode and reproduce the report's numbers. The remaining notebooks have not yet been run in FULL mode in this repository.

**Part 1 (DLGN).** The DLGN code of Part 1 is not included here. Add it in a folder such as `part1_dlgn/` if you want it in the same repository.

## Getting started in VS Code

1. **Install the tools** (once):
   * Python 3.10 or newer: <https://www.python.org/downloads/> (on Windows, tick "Add python.exe to PATH" during installation).
   * VS Code: <https://code.visualstudio.com/>
   * Git: <https://git-scm.com/downloads>
   * In VS Code, open the Extensions view (`Ctrl+Shift+X`, or `Cmd+Shift+X` on Mac) and install **Python** and **Jupyter** (both by Microsoft).
2. **Open the folder.** Unzip the repository, then in VS Code choose *File → Open Folder…* and select the unzipped folder.
3. **Create a virtual environment.** Open the Command Palette (`Ctrl+Shift+P` / `Cmd+Shift+P`), run **Python: Create Environment**, choose **Venv**, pick your Python version, and tick `requirements.txt` when asked. VS Code creates `.venv` and installs the packages.
   *Alternatively, in a terminal (`` Ctrl+` ``) inside the folder:*
   ```bash
   python -m venv .venv
   # Windows:      .venv\Scripts\activate
   # Mac / Linux:  source .venv/bin/activate
   pip install -r requirements.txt
   ```
4. **Run a notebook.** Open `notebooks/01_data_and_sanity_checks.ipynb`. Click **Select Kernel** (top right) and choose the `.venv` environment. Then click **Run All**. Figures appear inline and are saved to `figures/`.
5. **Reproduce the report's numbers.** Change `QUICK = True` to `QUICK = False` in the first code cell, then **Run All** again. Run notebook 02 before 03 (03 uses the matrix Q that 02 saves).

## Conventions

* Labels: left child = +1. Splits are QR-orthonormal (seed 1); training data use seed 3, test data seed 4.
* Network: bias-free ReLU MLP, single logit, logistic loss, PyTorch-style uniform initialisation `U(±1/sqrt(fan_in))`.
* "Theory-matched" runs: full-batch gradient descent, output layer fixed. "Standard" runs: Adam, batch 64, all layers trained.
* Alignment: a neuron's best |cos| with a split normal; a split is captured when some first-layer neuron exceeds 0.8.
