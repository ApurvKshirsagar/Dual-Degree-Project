"""Helpers shared by several notebooks: gradient-descent runs with logging, the purification
attribution, the coupling-matrix measurement, and small analysis utilities.
All functions use the NumPy network of lib.py (bias-free ReLU MLP, logistic loss)."""
import numpy as np
from lib import grads, forward, align, init_net


def init_one_layer_fixed(K, d, seed, rng_offset=1000):
    """One hidden layer for the theory-matched runs: w_k ~ N(0, I/d), output weights +-1/K (fixed)."""
    g = np.random.default_rng(rng_offset + seed)
    return {'W': [(g.standard_normal((K, d)) / np.sqrt(d)).astype(np.float32)],
            'a': (np.where(np.arange(K) % 2 == 0, 1.0, -1.0) / K).astype(np.float32)}


def gd_run(P, X, y, T, eta, steps, train_deep=True, log_every=25, snapshot=False, loss='logistic', proj=None):
    """Full-batch gradient descent on the hidden layers (the output layer is never trained).
    proj: optional unit vector in input space removed from every first-layer update (causal test).
    Returns (log, snapshots); log entries hold the step, best |cos| per split (node), best |cos|
    per upper-split mode (mode) and the training accuracy."""
    log, snaps = [], {}
    for t in range(1, steps + 1):
        gW, ga, f = grads(P, X, y, loss=loss)
        if proj is not None:
            gW[0] = gW[0] - np.outer(gW[0] @ proj, proj)
        P['W'][0] += eta * gW[0]
        if train_deep:
            for l in range(1, len(P['W'])):
                P['W'][l] += eta * gW[l]
        if t % log_every == 0:
            node, mode = align(P['W'][0], T)
            log.append(dict(t=t, node=node, mode=mode, acc=float((np.sign(f) == y).mean())))
            if snapshot:
                snaps[t] = {'W': [W.copy() for W in P['W']], 'a': P['a'].copy()}
    return log, snaps


def capture_steps(log, thr=0.8, key='t'):
    """First logged time (key 't' = gradient step, 'epoch' = epoch) at which each split's
    best |cos| exceeds thr (-1 if never)."""
    M = len(log[0]['node']); cap = np.full(M, -1.0)
    for e in log:
        new = (e['node'] > thr) & (cap < 0)
        cap[new] = e[key]
    return cap


def lens_blinder(P, X):
    """G_k(x) 1[w_k.x > 0] for every input and first-layer neuron (backpropagate a unit residue)."""
    f, hs, zs = forward(P, X)
    delta = P['a'][None, :] * (zs[-1] > 0)
    for l in range(len(P['W']) - 1, 0, -1):
        delta = (delta @ P['W'][l]) * (zs[l - 1] > 0)
    return f, zs, delta


def purity_drive(P, X, y, T):
    """Exact four-part decomposition of the purification drive of the most root-aligned neuron:
    (label / label-free residue) x (constant / input-dependent lens).  Returns each part of
    d/dt log(|a.e0| / |a.h0|) and the neuron's purity."""
    M = T['M']; U = T['U']
    e0 = np.eye(M, dtype=np.float32)[0]
    h0 = (T['V'][0] - T['V'][1]) / np.sqrt(2)          # root Haar vector
    f, zs, GB = lens_blinder(P, X)
    W1 = P['W'][0]; A = W1 @ U.T
    k = int(np.argmax(np.abs(A[:, 0]) / np.linalg.norm(W1, axis=1)))
    act = zs[0][:, k] > 0; Gbar = GB[act, k].mean()
    Gc = np.where(act, Gbar, 0.0); Gv = GB[:, k] - Gc
    lab = 0.5 * y; free = -0.5 * np.tanh(f / 2)
    a_u, a_h = A[k] @ e0, A[k] @ h0
    out = {}
    for name, w in [('label x constant lens', lab * Gc), ('label x varying lens', lab * Gv),
                    ('label-free x constant lens', free * Gc), ('label-free x varying lens', free * Gv)]:
        g = (w[:, None] * X).mean(0) @ U.T
        out[name] = float(g @ e0 / a_u - g @ h0 / a_h)
    out['purity'] = float(a_u ** 2 / (a_u ** 2 + a_h ** 2))
    return out


def coupling_matrix(P, W1_base, X, y, T, v, eps_frac=0.05):
    """Measure M_v (K x K) by central differences: perturb neuron k along mode v (tree coordinates)
    and record every neuron's gradient component along v.  Returns the symmetrised matrix and the
    relative asymmetry of the raw estimate."""
    U = T['U']; K = W1_base.shape[0]; nrm = np.linalg.norm(W1_base, axis=1)
    Mv = np.zeros((K, K))
    for k in range(K):
        e = eps_frac * nrm[k]; D_ = np.zeros_like(W1_base); D_[k] = e * (v @ U)
        P['W'][0] = W1_base + D_; gp = (grads(P, X, y)[0][0] @ U.T) @ v
        P['W'][0] = W1_base - D_; gm = (grads(P, X, y)[0][0] @ U.T) @ v
        Mv[:, k] = (gp - gm) / (2 * e)
    P['W'][0] = W1_base.copy()
    asym = np.linalg.norm(Mv - Mv.T) / np.linalg.norm(Mv + Mv.T)
    return (Mv + Mv.T) / 2, float(asym)


def mode_growth(P, W1_base, X, y, T, eta, fit_end, train_deep, proj=None, seed=7, fit_start=20):
    """Start GD from the tree-orthogonal base point plus a 1% random tree component and fit the
    growth rate per step of the root modes between fit_start and fit_end."""
    U = T['U']; K = W1_base.shape[0]; nrm = np.linalg.norm(W1_base, axis=1)
    vp, vm = T['V'][0], T['V'][1]
    Q = {'W': [W.copy() for W in P['W']], 'a': P['a'].copy()}
    g0 = np.random.default_rng(seed).standard_normal((K, T['M'])) * 0.01 * nrm[:, None] / np.sqrt(T['M'])
    Q['W'][0] = W1_base + (g0 @ U).astype(np.float32)
    amp = []
    for t in range(fit_end + 1):
        A = Q['W'][0] @ U.T; amp.append((np.linalg.norm(A @ vp), np.linalg.norm(A @ vm)))
        gW, ga, f = grads(Q, X, y)
        if proj is not None:
            gW[0] = gW[0] - np.outer(gW[0] @ proj, proj)
        Q['W'][0] += eta * gW[0]
        if train_deep:
            for l in range(1, len(Q['W'])):
                Q['W'][l] += eta * gW[l]
    amp = np.array(amp); ts = np.arange(fit_start, fit_end + 1)
    return max(np.polyfit(ts, np.log(amp[fit_start:fit_end + 1, j]), 1)[0] for j in (0, 1))


def auc(score, pos):
    """Probability that a random positive scores higher than a random negative (ties count 1/2)."""
    s1, s0 = score[pos], score[~pos]
    if len(s1) == 0 or len(s0) == 0:
        return np.nan
    return float(np.mean([(a > b) + 0.5 * (a == b) for a in s1 for b in s0]))


def rank_of(values, idx):
    """Rank (1 = largest) of entry idx within values."""
    return int((values > values[idx]).sum()) + 1
