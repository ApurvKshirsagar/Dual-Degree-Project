# Measured training trajectory of ReLU networks on COB-ODT data

Code that trains bias-free ReLU networks on COB-ODT data and measures, at every checkpoint, how the first-layer neurons
align with the tree's directions. It produces the measured training-trajectory figure of the presentation.

## Start here: `training_trajectory.ipynb`

The notebook reproduces the three-panel training-trajectory figure from scratch, using the original code below (copied into
one place). It was executed end to end here: its 5 runs matched the original raw files **exactly** (maximum difference 0
for every measured array, including the first-layer weights), and the figure it draws is pixel-identical to the one
from `analyze_trajectory.py`. It also contains the per-neuron purification analysis (section 10b). Re-run it
with *Run All* (about 1.5 minutes on a CPU).

## What was run

| Item | Setting |
|---|---|
| Data | x uniform on the unit sphere in R^100; depth-4 complete, orthogonal, balanced oblique tree (15 splits; tree seed 1) |
| Train / test | 128,000 points (seed 3) / 32,000 points (seed 4); train loss and accuracy on a fixed 32,000-point subset |
| Model | bias-free ReLU network, width 40, with 1, 2 or 3 hidden layers; all layers trainable; `init_net` from the repository (uniform, 1/sqrt(fan-in), seed 1000+s) |
| Loss / optimiser | logistic loss; Adam (lr 1e-3, betas 0.9/0.999, eps 1e-8), batch 64, no weight decay; batch order seed 5000+s |
| Length | 50 epochs = 100,000 Adam steps |
| Seeds | 5 per depth (s = 0..4), 15 runs in total |
| Checkpoints | step 0 plus 160 log-spaced steps between 1 and 100,000 (dense early) |

Data, model, initialisation and optimiser are those of the report's standard runs (`02_relu_feature_learning/src/lib.py` in this
repository, which the script imports).

## Measured at every checkpoint (first layer)

- train and test logistic loss and accuracy
- best |cos| between any neuron and each of the 15 splits; number captured (|cos| > 0.8)
- best |cos| with the constant terminal direction ĉ
- best |cos| with every eigenmode mixture v_i^+ and v_i^- (14 of them)
- root components α = w·u₀/‖w‖ and β = w·ĥ₀/‖w‖ of the neuron that is most root-aligned at the end,
  tracked from initialisation, and its purity α²/(α²+β²); the same for the currently most root-aligned neuron
- tree norm ‖P_E w‖ and off-tree norm ‖P_⊥ w‖ of every neuron
- the full first-layer weight matrix (so anything else can be recomputed)

## Files

Code:

- `training_trajectory.ipynb` — the standalone notebook (start here)
- `trajectory_experiment.py` — training + checkpoint measurements (one run per call)
- `run_all.sh` — the 15 runs (3 depths × 5 seeds)
- `analyze_trajectory.py` — event times, aligned plots, CSV export
- `build_notebook.py` — the script that assembled the notebook from the original code

The data, tree and network code is imported from `../02_relu_feature_learning/src/lib.py`.

Generated when you run the code (not stored in the repository):

- `results/traj_d{depth}_s{seed}.npz` — raw measurements for every run (includes first-layer weights), from `run_all.sh`
- `results/trajectory_long.csv`, `results/summary.json` — all scalar measurements; event times per run and medians per depth
- `figures/trajectory_depth{1,2,3}.png|pdf`, `figures/trajectory_depth_comparison.png|pdf` — aligned panels per depth; 1 vs 2 vs 3 hidden layers
- `figures/trajectory_slide_depth3.png|pdf` — the figure used in the presentation, from `analyze_trajectory.py`
- `results_notebook/` — what the notebook writes (depth-3 raw files, events, per-neuron results, the same figure).
  If `results/` from `run_all.sh` exists, the notebook also checks that its runs match those files exactly.

**Checkpoints saved.** At every checkpoint the runs saved the measured statistics and the full first-layer weight matrix
(`W1`, shape 138 × 40 × 100 in each `.npz`). Deeper layers, output weights and Adam state were not saved. The notebook's
`save_full_checkpoints=True` option saves them too, if you want them.

**Hardware.** CPU only (numpy), 2-core Intel Xeon 2.3 GHz; 15–20 s per run of 100,000 Adam steps; under 1 GB of memory.
A GPU is not needed, and a GPU (PyTorch, CUDA/MPS) port would change the arithmetic and random streams, so it would not
reproduce these exact curves.

Reproduce: `python trajectory_experiment.py --depth 3 --seed 0 --epochs 50` (about 20 s per run on one CPU core),
then `python analyze_trajectory.py`. Requires numpy and matplotlib; the script imports the shared library `../02_relu_feature_learning/src/lib.py`.

## What the data show (3 hidden layers, medians over 5 seeds)

Events are defined in `analyze_trajectory.py` and found from the data, not fixed in advance.

| Event | Adam step | Measurement |
|---|---|---|
| ĉ alignment peaks | ≈ 440 | best |cos| with ĉ = 0.64; test loss 0.65, accuracy 62% |
| Root mixture alignment peaks | ≈ 2,000 | mixture 0.90; root split 0.73 at that moment |
| Root split captured (> 0.8) | ≈ 3,330 | mixture still 0.88 |
| Root split overtakes the mixture | ≈ 5,520 | |
| All 7 upper splits captured | ≈ 18,900 | 5 of 5 seeds |
| End (step 100,000) | | 14 of 15 splits captured, test accuracy 95.0%, off-tree share of weight norm 0.93 → 0.08 |

Across depths (medians): root captured at ≈ 6,380 / 5,940 / 3,330 steps for 1 / 2 / 3 hidden layers;
all upper splits captured in 0/5, 4/5 and 5/5 runs; final test accuracy 72.7%, 90.6%, 95.0%;
final splits captured 7, 11, 14. With a single hidden layer the off-tree norm of the median neuron grows
(×2.3) although its share of the weight norm falls (0.93 → 0.29); with 2–3 hidden layers it shrinks
to about half its initial size.

### Does the same neuron form a mixture and then purify?

The curves on the slide take the best neuron separately for each direction, so they alone do not show this.
Tracking individual neurons (notebook section 10b):

- In every seed, the **first** neuron to capture the root first grows its root component α and its contrast component β
  together (both 0.5–0.6 at their joint peak, steps ≈ 1,100–1,900); its purity α²/(α²+β²) is 0.45–0.63 when it first
  becomes clearly aligned, 0.70–0.84 when it crosses 0.8, and 1.00 at the end, as β decays to about 0.
- Over all 37 neurons that end up root-aligned (> 0.8) across the 5 seeds, 26 are mixture-like (purity 0.35–0.65)
  when they first become clearly aligned (|cos| ≥ 0.5 with the root or a root mixture); 9 are already mostly root
  (purity > 0.8) by then. All end with purity ≥ 0.96.

So mixture formation followed by purification within one neuron is the typical path, and the path of the first
root neuron in every seed, but not the only one.

### How the slide's event steps are computed

Each event is found for each seed separately from its own curves, and the slide shows the **median over the 5 seeds of
the per-seed event steps** (not times read off the median curve):

| Event | Per-seed steps (seeds 0–4) | Median |
|---|---|---|
| ĉ alignment peaks (argmax) | 438, 438, 353, 506, 471 | 438 |
| root-mixture alignment peaks (argmax) | 2490, 2154, 1864, 2004, 2004 | 2004 |
| root split first > 0.8 | 3845, 3327, 2878, 4778, 1864 | 3327 |
| root split > root mixture, after the mixture first passed 0.8 | 5937, 5523, 3845, 6383, 3577 | 5523 |
| all 7 upper splits > 0.8 | 20332, 21859, 16362, 18912, 17591 | 18912 |

The slide rounds these to tens (≈ 440, 2,000, 3,330, 5,520, 18,910). Steps can only take checkpoint values (about 7%
apart on the log grid).

Caveats: 5 seeds; one tree; one width and learning rate; Adam only. These are new measurements
that are not yet in the report.
