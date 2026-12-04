"""Builds training_trajectory.ipynb from the original experiment code (trajectory_experiment.py,
src/lib.py of the repository and analyze_trajectory.py). Run once; then execute the notebook."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md(r"""# Measured training trajectory of a ReLU network on decision-tree data

This notebook reproduces the three-panel figure on **slide 5** of the midterm presentation
("The Measured Training Trajectory: Distinct Stages Emerge"), from scratch.

**Provenance.** The figure on the slide was produced by actually running this experiment. The code below is the
original code, copied into one place: the data, tree and network functions come verbatim from `src/lib.py` of the
`ddp-relu-feature-learning` repository; the training loop and measurements from `trajectory_experiment.py`; the event
definitions and the figure from `analyze_trajectory.py`. Nothing in this notebook is hard-coded from the earlier results:
every number and curve is computed from the runs made here.

**What you get.** Running all cells trains 5 networks (3 hidden layers, seeds 0–4), records 138 checkpoints each,
recomputes the five events, redraws the figure, adds a per-neuron analysis of purification, and (optionally) compares
the result with the saved raw data from the original runs.

**Runtime.** About 15–20 s per run on one CPU core (Intel Xeon 2.3 GHz, numpy 2.5), so about 1.5 min for the
5 runs of the slide, plus about 1 min for measurements and plots. Memory: under 1 GB.

**CPU / CUDA / Apple MPS.** The experiment is written in numpy and runs on the CPU. That is deliberate: the
networks are tiny (100–40–40–40–1, batch 64), so a GPU would not be faster, and a GPU port (PyTorch on CUDA or MPS)
would change the floating-point arithmetic and the random streams, so it could not reproduce these exact curves.
For exact reproduction, keep the numpy code below.""")

md("## 1. Imports and experiment configuration\nEvery setting of the experiment is in this one cell.")
code(r"""import os, json, time
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

CONFIG = dict(
    # data
    d=100,                 # input dimension
    D=4,                   # tree depth -> M = 2**D - 1 = 15 splits (7 upper, 8 terminal)
    tree_seed=1,           # the SAME tree for every network seed
    n_train=128_000,       # sampled ONCE (seed 3) and reused; reshuffled every epoch
    n_test=32_000,         # sampled once (seed 4)
    train_seed=3, test_seed=4,
    n_train_eval=32_000,   # fixed subset of the training set used to report train loss / accuracy
    # model
    hidden_layers=3,       # 3 hidden layers of width 40 (slide 5); 1 or 2 for the depth comparison
    width=40,
    # optimiser: mini-batch Adam on the fixed finite training set (not population GD, not full-batch GD)
    lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0,
    batch_size=64,
    epochs=50,             # 2,000 steps per epoch -> 100,000 Adam steps
    # seeds: network seed s sets the initialisation (generator 1000+s) and the batch order (generator 5000+s)
    seeds=[0, 1, 2, 3, 4],
    # checkpoints: step 0 plus round(logspace(0, log10(total_steps), n_checkpoints)), duplicates removed (138 in total)
    n_checkpoints=160,
    capture_threshold=0.8,
    # saving
    save_full_checkpoints=False,  # the original runs saved the first-layer weights at every checkpoint, not the deeper layers
    out_dir='results_notebook',
    compare_with_original='results',  # folder with the original traj_d*_s*.npz files (set to None to skip)
)
os.makedirs(CONFIG['out_dir'], exist_ok=True)
print(json.dumps(CONFIG, indent=1))""")

md(r"""**Answers to the configuration questions**

| Question | Answer |
|---|---|
| Optimiser | **Adam, mini-batch** (batch 64) on a fixed finite training set. Not population GD, not full-batch GD. |
| Adam settings | lr 1e-3, β₁ = 0.9, β₂ = 0.999, ε = 1e-8, bias correction on, **no weight decay** |
| Fresh samples? | **No.** 128,000 training points are drawn once (seed 3) and reshuffled each epoch. |
| Train / test sizes | 128,000 / 32,000 (train loss and accuracy are reported on a fixed 32,000-point subset of the training set) |
| Initialisation | every weight matrix uniform on [−1, 1] divided by √fan-in, including the output weights (repository `init_net`) |
| Biases | **None** in any layer (every split passes through the origin) |
| Trainable layers | **All layers, throughout training** (first layer, hidden layers and output weights) |
| Seeds | network seeds 0, 1, 2, 3, 4 (initialisation generator 1000+s, batch-order generator 5000+s) |
| Same tree? | **Yes**: one tree (seed 1) and one dataset for all seeds; only initialisation and batch order change |
| Checkpoints | step 0 and 160 log-spaced steps between 1 and 100,000, rounded and de-duplicated: **138 checkpoints**, dense early (every step up to step 10) |
| What was saved | the measured statistics **and the full first-layer weight matrix** at every checkpoint; deeper layers and output weights were **not** saved (set `save_full_checkpoints=True` to save them too) |
| Hardware | **CPU** (numpy), one core per run; two runs in parallel on a 2-core Intel Xeon 2.3 GHz |""")

md("## 2. Random seed configuration\nEach source of randomness has its own generator, so changing one does not shift another.")
code(r"""SEED_TABLE = {
    'tree (split directions)': f"np.random.default_rng({CONFIG['tree_seed']})",
    'training inputs': f"np.random.default_rng({CONFIG['train_seed']})",
    'test inputs': f"np.random.default_rng({CONFIG['test_seed']})",
    'initialisation of network seed s': 'np.random.default_rng(1000 + s)',
    'batch order of network seed s': 'np.random.default_rng(5000 + s)',
}
for k, v in SEED_TABLE.items(): print(f'{k:35s} {v}')""")

md(r"""## 3. Synthetic decision-tree dataset
Inputs are uniform on the unit sphere in ℝ^d (a standard Gaussian vector divided by its length). The label is read off
a complete, balanced oblique decision tree: starting at the root (node 0), an input goes to the left child `2k+1` if
`u_k · x ≤ 0` and to the right child `2k+2` otherwise; after D splits it reaches a leaf, and the label is +1 for a
left leaf and −1 for a right leaf. (Code verbatim from the repository's `sample` and `route`.)""")
code(r"""def sample(N, d, seed):
    X = np.random.default_rng(seed).standard_normal((N, d)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X

def route(X, T):
    S = X @ T['U'].T; node = np.zeros(len(X), int)
    for _ in range(T['D']):
        node = 2 * node + 1 + (S[np.arange(len(X)), node] > 0)
    return np.where(node % 2 == 1, 1.0, -1.0).astype(np.float32)""")

md(r"""## 4. Orthogonal tree directions and special directions
The M = 15 split normals u₀ … u₁₄ are the rows of `U`: orthonormal vectors from a QR decomposition of a Gaussian
matrix. Nodes 0–6 are **upper** splits and nodes 7–14 are **terminal** splits (the last internal level).

In tree coordinates (e_i = the i-th split) the function also builds:
* ĥ_i = (left minus right terminal splits below i)/√n_i, the terminal contrast of upper split i;
* the eigenmode mixtures v_i^± = (e_i ± ĥ_i)/√2 of the hierarchy matrix Q (Result 2);
* ĉ = (sum of the 8 terminal splits)/√8, the linear-signal direction (Result 1).

Multiplying by `U` maps them into input space. (Code verbatim from the repository's `make_tree`.)""")
code(r"""def make_tree(d, D, seed=1):
    M = 2 ** D - 1
    U = np.linalg.qr(np.random.default_rng(seed).standard_normal((d, M)))[0].T.astype(np.float32)  # M x d
    first_term = 2 ** (D - 1) - 1
    upper = list(range(first_term)); term = list(range(first_term, M))

    def leaves(i):
        out, st = [], [i]
        while st:
            k = st.pop()
            if k >= first_term: out.append(k)
            else: st += [2 * k + 1, 2 * k + 2]
        return out
    lvl = np.floor(np.log2(np.arange(M) + 1)).astype(int)
    # Q eigenbasis (rows): v_i^+, v_i^- for upper i, then constant terminal vector
    V, q, vlev = [], [], []
    for i in upper:
        h = np.zeros(M)
        for j in leaves(i): h[j] = 1.0 if j in leaves(2 * i + 1) else -1.0
        n_i = len(leaves(i)); h /= np.sqrt(n_i); e = np.eye(M)[i]
        V += [(e + h) / np.sqrt(2), (e - h) / np.sqrt(2)]; q += [np.sqrt(n_i), -np.sqrt(n_i)]; vlev += [lvl[i], lvl[i]]
    c = np.zeros(M); c[term] = 1 / np.sqrt(len(term)); V.append(c); q.append(0.0); vlev.append(-1)
    return dict(U=U, M=M, D=D, d=d, upper=upper, term=term, lvl=lvl, V=np.array(V, dtype=np.float32),
                q=np.array(q), vlev=np.array(vlev))

d, D = CONFIG['d'], CONFIG['D']
T = make_tree(d, D, CONFIG['tree_seed'])
M = T['M']; lvl = T['lvl']
U, Vm = T['U'].astype(np.float64), T['V'].astype(np.float64)
Vin = Vm @ U                     # rows in input space: v_0^+, v_0^-, v_1^+, ..., v_6^-, c-hat (orthonormal)
chat_in = Vin[-1]
first_term = 2 ** (D - 1) - 1
h0 = np.zeros(M); h0[first_term:first_term + 4] = 1; h0[first_term + 4:] = -1; h0 /= np.sqrt(8)
h0_in = h0 @ U                   # root's terminal contrast in input space
u0 = U[0]                        # root split

X = sample(CONFIG['n_train'], d, CONFIG['train_seed']); y = route(X, T)
Xt = sample(CONFIG['n_test'], d, CONFIG['test_seed']); yt = route(Xt, T)
Xs, ys = X[:CONFIG['n_train_eval']], y[:CONFIG['n_train_eval']]
print('orthonormality error of U:', np.abs(U @ U.T - np.eye(M)).max())
print('fraction of +1 labels: train %.4f, test %.4f' % ((y > 0).mean(), (yt > 0).mean()))
print('levels of the 15 splits:', lvl)""")

md(r"""## 5. ReLU network and initialisation
f(x) = a · ReLU(W_L … ReLU(W_1 x)), with no biases. Each matrix is uniform on [−1, 1] divided by √fan-in.
(Verbatim from the repository's `init_net` and `forward`.)""")
code(r"""def init_net(arch, d, K, seed, out_scale=None):
    g = np.random.default_rng(1000 + seed)
    uni = lambda s, f: (g.uniform(-1, 1, s) / np.sqrt(f)).astype(np.float32)
    if arch == 1:
        P = {'W': [uni((K, d), d)], 'a': uni((K,), K)}
    else:
        P = {'W': [uni((K, d), d)] + [uni((K, K), K) for _ in range(arch - 1)], 'a': uni((K,), K)}
    return P

def forward(P, X):
    hs, zs = [X], []
    for W in P['W']:
        z = hs[-1] @ W.T; zs.append(z); hs.append(np.maximum(z, 0))
    return hs[-1] @ P['a'], hs, zs""")

md(r"""## 6. Loss function and optimiser
Logistic loss: L = mean over inputs of log(1 + exp(−y f(x))). `grads` returns the **negative** gradients
(ascent directions); its residue is R = y / (1 + exp(y f)) = −∂L/∂f. Adam then **adds** the bias-corrected step,
which is the same as Adam descending on L. (`grads` verbatim from the repository.)

The reported loss uses `np.logaddexp(0, −y f)`, the numerically stable form of log(1 + e^{−y f}).""")
code(r"""def grads(P, X, y, loss='logistic', R_override=None):
    # Ascent directions (minus loss gradients) for all layers. loss: 'logistic' or 'corr' (residue = y/2).
    f, hs, zs = forward(P, X); N = len(X)
    if R_override is not None: R = R_override
    elif loss == 'logistic': R = y / (1 + np.exp(np.clip(y * f, -50, 50)))
    else: R = 0.5 * y
    delta = (R[:, None] * P['a'][None, :]) * (zs[-1] > 0)
    gW = [None] * len(P['W'])
    ga = (R[:, None] * hs[-1]).mean(0)
    for l in range(len(P['W']) - 1, -1, -1):
        gW[l] = delta.T @ hs[l] / N
        if l > 0: delta = (delta @ P['W'][l]) * (zs[l - 1] > 0)
    return gW, ga, f

def logistic(f, yy):
    return float(np.mean(np.logaddexp(0.0, -yy * f)))""")

md(r"""## 7–9. Training loop, checkpointing and feature-alignment measurements
One function trains one network and records everything at the checkpoints. This is `trajectory_experiment.py`
written as a function (same operations in the same order).

**Definitions (first layer, neuron k with weight w_k ∈ ℝ^100).** All cosines use the **full** weight vector
w_k (tree part plus off-tree part), never only its projection onto the tree space:

* alignment with a unit direction z: cos(w_k, z) = (w_k · z)/‖w_k‖;
* **split alignment** of split i: max over the 40 neurons of |cos(w_k, u_i)|; a split is **captured** when this exceeds 0.8;
* **ĉ alignment**: max_k |cos(w_k, ĉ)|;
* **mixture alignment** of mode v: max_k |cos(w_k, v)|; the plotted **root mixture** curve is max(alignment with v₀⁺, alignment with v₀⁻);
* **tree norm** ‖U w_k‖ (length of the projection onto the 15 split directions) and **off-tree norm** √(‖w_k‖² − ‖U w_k‖²);
  **off-tree share** = off-tree norm / ‖w_k‖;
* **root components** α_k = w_k · u₀/‖w_k‖ and β_k = w_k · ĥ₀/‖w_k‖; **purity** α²/(α² + β²) is ½ on the mixture and 1 on the pure root.

Each maximum over neurons is taken **independently** for each direction and checkpoint, so the root-split and root-mixture
curves may come from different neurons. Section 10b checks individual neurons.""")
code(r"""def run(hidden_layers, seed, cfg=CONFIG, verbose=True):
    steps_per_epoch = int(np.ceil(cfg['n_train'] / cfg['batch_size']))
    total = steps_per_epoch * cfg['epochs']
    ck = np.unique(np.concatenate([[0], np.round(np.logspace(0, np.log10(total), cfg['n_checkpoints'])).astype(int)]))
    ck_set = set(ck.tolist())

    P = init_net(hidden_layers, d, cfg['width'], seed)
    rec = {k: [] for k in ['step', 'epoch', 'train_loss', 'test_loss', 'train_acc', 'test_acc',
                           'split_cos', 'chat_cos', 'mode_cos', 'W1', 'tree_norm', 'offtree_norm']}
    full = []

    def record(step):
        f_te = forward(P, Xt)[0]; f_tr = forward(P, Xs)[0]
        W = P['W'][0].astype(np.float64)
        nrm = np.linalg.norm(W, axis=1, keepdims=True); Wn = W / nrm          # full weight vectors, normalised
        rec['step'].append(step); rec['epoch'].append(step / steps_per_epoch)
        rec['train_loss'].append(logistic(f_tr, ys)); rec['test_loss'].append(logistic(f_te, yt))
        rec['train_acc'].append(float((np.sign(f_tr) == ys).mean())); rec['test_acc'].append(float((np.sign(f_te) == yt).mean()))
        rec['split_cos'].append(np.abs(Wn @ U.T).max(0))                   # best |cos| per split (15,)
        rec['chat_cos'].append(float(np.abs(Wn @ chat_in).max()))
        rec['mode_cos'].append(np.abs(Wn @ Vin[:-1].T).max(0))             # best |cos| per eigenmode (14,)
        rec['W1'].append(W.astype(np.float32))                             # first layer saved at every checkpoint
        tree = W @ U.T
        rec['tree_norm'].append(np.linalg.norm(tree, axis=1))
        rec['offtree_norm'].append(np.sqrt(np.maximum((W ** 2).sum(1) - (tree ** 2).sum(1), 0)))
        if cfg['save_full_checkpoints']:
            full.append({'step': step, 'W': [w.copy() for w in P['W']], 'a': P['a'].copy()})

    g = np.random.default_rng(5000 + seed)
    params = P['W'] + [P['a']]
    m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
    b1, b2, eps, lr = cfg['beta1'], cfg['beta2'], cfg['eps'], cfg['lr']
    t = 0; t0 = time.time()
    record(0)
    for ep in range(cfg['epochs']):
        perm = g.permutation(cfg['n_train'])
        for s in range(0, cfg['n_train'], cfg['batch_size']):
            idx = perm[s:s + cfg['batch_size']]
            gW, ga, _ = grads(P, X[idx], y[idx])
            t += 1
            for k, (p, gk) in enumerate(zip(params, gW + [ga])):
                m[k] = b1 * m[k] + (1 - b1) * gk; v[k] = b2 * v[k] + (1 - b2) * gk * gk
                p += lr * (m[k] / (1 - b1 ** t)) / (np.sqrt(v[k] / (1 - b2 ** t)) + eps)
                if cfg['weight_decay']: p *= (1 - lr * cfg['weight_decay'])     # 0 in the original runs
            if t in ck_set: record(t)
        if verbose and (ep + 1) % 10 == 0:
            print(f'  depth {hidden_layers} seed {seed} epoch {ep + 1}: test acc {rec["test_acc"][-1]:.4f}  '
                  f'captured {(rec["split_cos"][-1] > cfg["capture_threshold"]).sum()}/15  ({time.time() - t0:.0f}s)', flush=True)
    out = {k: np.array(vv) for k, vv in rec.items()}
    out['W1_init'] = out['W1'][0]
    if cfg['save_full_checkpoints']:
        np.save(os.path.join(cfg['out_dir'], f'full_checkpoints_d{hidden_layers}_s{seed}.npy'), full, allow_pickle=True)
    return out""")

code(r"""runs = {}
t_all = time.time()
for s in CONFIG['seeds']:
    runs[s] = run(CONFIG['hidden_layers'], s)
    np.savez_compressed(os.path.join(CONFIG['out_dir'], f"traj_d{CONFIG['hidden_layers']}_s{s}.npz"), **runs[s])
print(f'{len(runs)} runs in {time.time() - t_all:.0f} s; checkpoints per run: {len(runs[0]["step"])}')""")

md(r"""### Check against the original runs
If the original raw files are present, compare them with what was just measured. With the same numpy code and seeds the
values should agree to floating-point precision; tiny differences can appear on a different CPU or numpy version
(different BLAS summation order), which can grow during training but should not change the curves visibly.""")
code(r"""src = CONFIG['compare_with_original']
if src and all(os.path.exists(os.path.join(src, f"traj_d{CONFIG['hidden_layers']}_s{s}.npz")) for s in CONFIG['seeds']):
    for s in CONFIG['seeds']:
        o = np.load(os.path.join(src, f"traj_d{CONFIG['hidden_layers']}_s{s}.npz"))
        diffs = {k: float(np.max(np.abs(o[k].astype(float) - runs[s][k].astype(float)))) for k in
                 ['step', 'test_loss', 'test_acc', 'split_cos', 'chat_cos', 'mode_cos', 'offtree_norm', 'W1']}
        print(f'seed {s}: max |original - notebook| ' + ', '.join(f'{k} {v:.1e}' for k, v in diffs.items()))
else:
    print('original raw files not found; skipping the comparison')""")

md(r"""## 10. Identification of training stages
The five events on the slide are found **per seed** from the measured curves, then summarised by the **median over
seeds of the per-seed event steps** (not read off the median curve). Definitions (from `analyze_trajectory.py`):

| Event | Definition for one seed |
|---|---|
| ① linear signal peaks | the checkpoint where ĉ alignment is largest |
| ② root mixture peaks | the checkpoint where root-mixture alignment is largest |
| ③ root captured | the first checkpoint where root-split alignment > 0.8 |
| ④ split overtakes mixture | the first checkpoint, after root-mixture alignment has exceeded 0.8 for the first time, where root-split alignment > root-mixture alignment |
| ⑤ all upper splits captured | the first checkpoint where all 7 upper splits exceed 0.8 |

Event times can only take checkpoint values, so they carry the resolution of the log-spaced grid
(neighbouring checkpoints differ by about 7%).""")
code(r"""def series(r):
    sc, mc = r['split_cos'], r['mode_cos']
    return dict(step=r['step'], test_loss=r['test_loss'], train_loss=r['train_loss'], test_acc=r['test_acc'],
                root=sc[:, 0], lvl1=np.median(sc[:, lvl == 1], 1), lvl2=np.median(sc[:, lvl == 2], 1),
                term=np.median(sc[:, lvl == 3], 1), chat=r['chat_cos'], root_mode=np.maximum(mc[:, 0], mc[:, 1]),
                captured=(sc > CONFIG['capture_threshold']).sum(1), cap_upper=(sc[:, :7] > CONFIG['capture_threshold']).sum(1),
                offtree_frac=np.median(r['offtree_norm'] / np.sqrt(r['offtree_norm'] ** 2 + r['tree_norm'] ** 2), 1))

def first(step, cond):
    idx = np.flatnonzero(cond)
    return int(step[idx[0]]) if len(idx) else None

def events_of(ser):
    st, thr = ser['step'], CONFIG['capture_threshold']
    i1, i2 = int(np.argmax(ser['chat'])), int(np.argmax(ser['root_mode']))
    return {
        'chat_peak_step': int(st[i1]), 'chat_peak': float(ser['chat'][i1]),
        'loss_at_chat_peak': float(ser['test_loss'][i1]), 'acc_at_chat_peak': float(ser['test_acc'][i1]),
        'root_mode_peak_step': int(st[i2]), 'root_mode_peak': float(ser['root_mode'][i2]), 'root_split_at_mode_peak': float(ser['root'][i2]),
        'root_captured': first(st, ser['root'] > thr),
        'root_split_overtakes_mode': first(st, (ser['root'] > ser['root_mode']) & (np.cumsum(ser['root_mode'] > thr) > 0)),
        'all_upper_captured': first(st, ser['cap_upper'] == 7),
        'final_captured': int(ser['captured'][-1]), 'final_test_acc': float(ser['test_acc'][-1]),
        'offtree_share_start': float(ser['offtree_frac'][0]), 'offtree_share_end': float(ser['offtree_frac'][-1]),
    }

SER = {s: series(r) for s, r in runs.items()}
EVT = {s: events_of(SER[s]) for s in runs}
keys = list(EVT[0])
print('per-seed values')
print(f"{'quantity':28s}" + ''.join(f'  seed {s:>2d}' for s in runs) + '   median')
for k in keys:
    vals = [EVT[s][k] for s in runs]
    ok = [v for v in vals if v is not None]
    fmt = (lambda v: f'{v:8d}') if isinstance(ok[0], int) else (lambda v: f'{v:8.3f}')
    print(f'{k:28s}' + ''.join('  ' + (fmt(v) if v is not None else '    none') for v in vals) + '  ' + fmt(type(ok[0])(np.median(ok))) if ok else '')""")

md("## 11. Aggregation across seeds\nEach curve is the **median over the 5 seeds** at every checkpoint, and the shaded band is the **range (minimum to maximum)** over seeds. All seeds share the same checkpoint steps.")
code(r"""SEEDS = list(runs)
def band(ax, key, color, label, ls='-', lw=1.8, start=1):
    m = SER[SEEDS[0]]['step'] >= start
    x = SER[SEEDS[0]]['step'][m]
    Y = np.array([SER[s][key][m] for s in SEEDS])
    ax.plot(x, np.median(Y, 0), color=color, ls=ls, lw=lw, label=label)
    if len(SEEDS) > 1: ax.fill_between(x, Y.min(0), Y.max(0), color=color, alpha=0.15, lw=0)

med_events = {k: float(np.median([EVT[s][k] for s in SEEDS if EVT[s][k] is not None])) for k in
              ['chat_peak_step', 'root_mode_peak_step', 'root_captured', 'root_split_overtakes_mode', 'all_upper_captured']}
print('event steps (median over seeds of per-seed events):', med_events)""")

md("## 12. The three-panel figure of slide 5\nSame plotting code as `fig_slide` in `analyze_trajectory.py`; vertical lines are the median event steps from section 10.")
code(r"""NAVY, ROOT, TERM, MIX, GRAY = '#0D2137', '#1E40AF', '#B45309', '#5B3E9A', '#64748B'
plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False, 'font.family': 'DejaVu Sans'})
ev = [(med_events['chat_peak_step'], 'ĉ peaks'), (med_events['root_mode_peak_step'], 'root mixture peaks'),
      (med_events['root_captured'], 'root captured'), (med_events['root_split_overtakes_mode'], 'split overtakes mixture'),
      (med_events['all_upper_captured'], 'all upper splits captured')]
B = band
fig, ax = plt.subplots(3, 1, figsize=(6.4, 6.1), sharex=True, gridspec_kw=dict(hspace=0.16, height_ratios=[1.0, 1.6, 0.95]))
B(ax[0], 'test_loss', NAVY, 'test logistic loss')
ax[0].axhline(np.log(2), color=GRAY, lw=0.9, ls='--')
ax[0].text(1.25, np.log(2) + 0.02, 'ln 2 ≈ 0.693 (chance level)', fontsize=9.5, color=GRAY, va='bottom')
ax[0].set_ylim(0.05, 0.82); ax[0].set_yticks([0.1, 0.3, 0.5, 0.7]); ax[0].set_ylabel('test loss')
ax[0].legend(frameon=False, fontsize=10, loc='lower left')
B(ax[1], 'chat', GRAY, 'ĉ (linear signal)', ls=':', lw=2.2)
B(ax[1], 'root_mode', MIX, 'root mixture v₀±', ls='--')
B(ax[1], 'root', ROOT, 'root split e₀')
B(ax[1], 'term', TERM, 'terminal splits (median)')
ax[1].axhline(0.8, color='k', lw=0.7, ls=':'); ax[1].text(1.25, 0.787, 'capture threshold 0.8', fontsize=9, color='k', va='top')
ax[1].set_ylabel('best |cos| with direction'); ax[1].set_ylim(0.15, 1.25); ax[1].set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax[1].legend(frameon=True, facecolor='white', edgecolor='none', framealpha=1, fontsize=9.5, loc='upper left', ncol=2, columnspacing=1.2, handlelength=1.8, borderaxespad=0.2)
B(ax[2], 'captured', NAVY, 'splits captured (of 15)')
a2 = ax[2].twinx(); B(a2, 'offtree_frac', GRAY, 'off-tree share ‖w⊥‖/‖w‖ (right axis)', ls='--')
a2.set_ylim(0, 1.05); a2.set_yticks([0, 0.5, 1]); a2.spines['right'].set_visible(True); a2.tick_params(labelsize=10, colors=GRAY)
a2.set_ylabel('off-tree share', fontsize=10, color=GRAY)
h1, l1 = ax[2].get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
ax[2].legend(h1 + h2, l1 + l2, frameon=False, fontsize=9.5, loc='center left')
ax[2].set_ylim(-0.8, 15.8); ax[2].set_yticks([0, 5, 10, 15]); ax[2].set_ylabel('splits captured')
ax[2].set_xscale('log'); ax[2].set_xlabel('Adam step (log scale; 2,000 steps = 1 epoch)')
for k, (x, lab) in enumerate(ev):
    for a in ax: a.axvline(x, color='#94A3B8', lw=0.8)
    ax[0].text(x, 1.03 + 0.15 * (k % 2), chr(9312 + k), transform=ax[0].get_xaxis_transform(), ha='center', va='bottom', fontsize=13, color=NAVY)
for ext in ('png', 'pdf'): fig.savefig(os.path.join(CONFIG['out_dir'], f'trajectory_slide_depth{CONFIG["hidden_layers"]}.{ext}'), dpi=220, bbox_inches='tight')
plt.show()
print('x-axis note: step 0 (initialisation) cannot be shown on a log axis; curves start at step 1.')""")

md(r"""## 10b. Does the *same* neuron form a mixture and then purify?
The root-split and root-mixture curves above are separate maxima over neurons, so on their own they do not show
that one neuron goes from mixture to root. Here we follow **individual neurons** using the first-layer weights
saved at every checkpoint.

A neuron *captures the root* if its final |cos(w, u₀)| > 0.8. For each such neuron we track |cos| with the root,
|cos| with v₀⁺ and v₀⁻, α, β, the purity α²/(α²+β²) (½ = exact mixture, 1 = pure root) and the off-tree share.
A neuron that sits exactly on a mixture has |cos(w, u₀)| = |cos(w, v₀^±)|/√2, and a neuron on the pure root has
|cos(w, v₀^±)| = |cos(w, u₀)|/√2; so a late mixture alignment near 0.71 is what a pure root neuron shows, not a mixture.""")
code(r"""def neuron_tracks(r):
    W = r['W1'].astype(np.float64); n = np.linalg.norm(W, axis=2)
    a = (W @ u0) / n; b = (W @ h0_in) / n
    cp = np.abs(W @ Vin[0]) / n; cm = np.abs(W @ Vin[1]) / n
    tree = np.linalg.norm(W @ U.T, axis=2)
    off = np.sqrt(np.maximum(n ** 2 - tree ** 2, 0)) / n
    return dict(root=np.abs(a), vplus=cp, vminus=cm, mix=np.maximum(cp, cm), alpha=a, beta=b,
                purity=a ** 2 / (a ** 2 + b ** 2), ratio=np.abs(a) / np.maximum(np.abs(b), 1e-12), off=off)

rows = []
for s in SEEDS:
    tr = neuron_tracks(runs[s]); st = runs[s]['step']; thr = CONFIG['capture_threshold']
    caps = np.flatnonzero(tr['root'][-1] > thr)
    capt = {k: int(np.argmax(tr['root'][:, k] > thr)) for k in caps}
    firstk = min(caps, key=lambda k: capt[k])
    for k in caps:
        i_al = int(np.argmax(np.maximum(tr['mix'][:, k], tr['root'][:, k]) >= 0.5))   # first substantial alignment
        i_cap = capt[k]
        rows.append(dict(seed=s, neuron=int(k), first_to_capture=bool(k == firstk),
                         step_aligned=int(st[i_al]), purity_when_aligned=float(tr['purity'][i_al, k]),
                         mix_minus_root_when_aligned=float(tr['mix'][i_al, k] - tr['root'][i_al, k]),
                         step_captured=int(st[i_cap]), purity_at_capture=float(tr['purity'][i_cap, k]),
                         purity_final=float(tr['purity'][-1, k]), offtree_share_start=float(tr['off'][0, k]),
                         offtree_share_end=float(tr['off'][-1, k])))
pur = np.array([r_['purity_when_aligned'] for r_ in rows])
print(f'{len(rows)} root-capturing neurons over {len(SEEDS)} seeds')
print(f'purity when the neuron first reaches |cos| >= 0.5 (with root or mixture): median {np.median(pur):.2f}, '
      f'quartiles {np.percentile(pur, 25):.2f}-{np.percentile(pur, 75):.2f}')
print(f'  mixture-like (0.35-0.65): {((pur > 0.35) & (pur < 0.65)).sum()} of {len(pur)};  already mostly root (>0.8): {(pur > 0.8).sum()}')
print(f'final purity: min {min(r_["purity_final"] for r_ in rows):.2f}')
print('\nfirst neuron to capture the root in each seed:')
for r_ in rows:
    if r_['first_to_capture']:
        print(f"  seed {r_['seed']} neuron {r_['neuron']:2d}: purity {r_['purity_when_aligned']:.2f} at step {r_['step_aligned']} "
              f"-> {r_['purity_at_capture']:.2f} at capture (step {r_['step_captured']}) -> {r_['purity_final']:.2f} at the end")
json.dump(rows, open(os.path.join(CONFIG['out_dir'], 'root_neurons.json'), 'w'), indent=1)""")

code(r"""cols = plt.cm.viridis(np.linspace(0, 0.85, len(SEEDS)))
fig, ax = plt.subplots(3, 2, figsize=(11, 8.4), sharex=True)
ax = ax.ravel()
for c, s in zip(cols, SEEDS):
    tr = neuron_tracks(runs[s]); st = runs[s]['step'][1:]
    k = [r_['neuron'] for r_ in rows if r_['seed'] == s and r_['first_to_capture']][0]
    ax[0].plot(st, tr['root'][1:, k], color=c, label=f'seed {s}, neuron {k}')
    ax[0].plot(st, tr['mix'][1:, k], color=c, ls='--')
    ax[1].plot(st, tr['vplus'][1:, k], color=c); ax[1].plot(st, tr['vminus'][1:, k], color=c, ls=':')
    ax[2].plot(st, np.abs(tr['alpha'][1:, k]), color=c); ax[2].plot(st, np.abs(tr['beta'][1:, k]), color=c, ls='--')
    ax[3].plot(st, tr['purity'][1:, k], color=c)
    ax[4].plot(st, tr['ratio'][1:, k], color=c)
    ax[5].plot(st, tr['off'][1:, k], color=c)
ax[0].set_title('|cos| with root (solid) and best root mixture (dashed)', fontsize=10); ax[0].axhline(0.8, color='k', lw=0.6, ls=':')
ax[1].set_title('|cos| with v₀⁺ (solid) and v₀⁻ (dotted)', fontsize=10)
ax[2].set_title('|α| = |w·u₀|/‖w‖ (solid), |β| = |w·ĥ₀|/‖w‖ (dashed)', fontsize=10)
ax[3].set_title('purity α²/(α²+β²): ½ = mixture, 1 = pure root', fontsize=10); ax[3].axhline(0.5, color='k', lw=0.6, ls=':')
ax[4].set_title('purification ratio |α/β| (log)', fontsize=10); ax[4].set_yscale('log'); ax[4].axhline(1, color='k', lw=0.6, ls=':')
ax[5].set_title('off-tree share ‖w⊥‖/‖w‖', fontsize=10)
for a in ax: a.set_xscale('log')
for a in ax[4:]: a.set_xlabel('Adam step (log)')
ax[0].legend(frameon=False, fontsize=8)
fig.suptitle('The first neuron to capture the root, in each seed (3 hidden layers)', fontsize=12)
fig.tight_layout()
for ext in ('png', 'pdf'): fig.savefig(os.path.join(CONFIG['out_dir'], f'root_neurons_depth{CONFIG["hidden_layers"]}.{ext}'), dpi=200, bbox_inches='tight')
plt.show()

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].hist(pur, bins=np.linspace(0, 1, 21), color='#1B7F79')
ax[0].axvline(0.5, color='k', lw=0.8, ls=':'); ax[0].set_xlabel('purity when first substantially aligned'); ax[0].set_ylabel('root-capturing neurons')
ax[0].set_title(f'all {len(rows)} root-capturing neurons, {len(SEEDS)} seeds', fontsize=10)
for r_ in rows:
    ax[1].plot([0, 1, 2], [r_['purity_when_aligned'], r_['purity_at_capture'], r_['purity_final']],
               color='#C0392B' if r_['first_to_capture'] else '#94A3B8', alpha=0.9 if r_['first_to_capture'] else 0.5, marker='o', ms=3)
ax[1].set_xticks([0, 1, 2]); ax[1].set_xticklabels(['first aligned', 'captured', 'end']); ax[1].set_ylabel('purity')
ax[1].set_title('red: first neuron to capture the root', fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(CONFIG['out_dir'], 'root_neurons_purity.png'), dpi=200, bbox_inches='tight'); plt.show()""")

md(r"""### Reading the per-neuron results
* If a neuron forms a mixture first, its purity is near ½ when it first becomes clearly aligned (its mixture |cos| then
  exceeds its root |cos| by roughly 30% of its tree share), and rises to 1 as it purifies.
* The printed summary and the histogram say how many root-capturing neurons follow that path; neurons that only
  become aligned late (after the network has already learned a lot) can reach the root without a mixture stage.
* The slide's events ②–④ are statements about the curves; the per-neuron check is what supports the reading
  "a neuron first learns a mixture and then purifies into the root".""")

md("## Save raw measurements\nAll measured arrays are already saved per seed as `traj_d{depth}_s{seed}.npz` in `out_dir`. A long-format CSV of the scalar curves is written here too.")
code(r"""with open(os.path.join(CONFIG['out_dir'], 'trajectory_long.csv'), 'w') as fh:
    keys = ['test_loss', 'train_loss', 'test_acc', 'root', 'lvl1', 'lvl2', 'term', 'chat', 'root_mode', 'captured', 'cap_upper', 'offtree_frac']
    fh.write('hidden_layers,seed,step,' + ','.join(keys) + '\n')
    for s in SEEDS:
        for i in range(len(SER[s]['step'])):
            fh.write(f"{CONFIG['hidden_layers']},{s},{int(SER[s]['step'][i])}," + ','.join(f'{float(SER[s][k][i]):.6g}' for k in keys) + '\n')
json.dump({'per_seed_events': {str(s): EVT[s] for s in SEEDS}, 'median_event_steps': med_events},
          open(os.path.join(CONFIG['out_dir'], 'events.json'), 'w'), indent=1)
print(sorted(os.listdir(CONFIG['out_dir'])))""")

nb['cells'] = C
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, 'training_trajectory.ipynb')
print('written', len(C), 'cells')
