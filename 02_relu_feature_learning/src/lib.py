"""Shared numpy library for COB-ODT ReLU experiments (general d, D)."""
import numpy as np


def make_tree(d, D, seed=1):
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


def sample(N, d, seed):
    X = np.random.default_rng(seed).standard_normal((N, d)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X


def route(X, T):
    S = X @ T['U'].T; node = np.zeros(len(X), int)
    for _ in range(T['D']):
        node = 2 * node + 1 + (S[np.arange(len(X)), node] > 0)
    return np.where(node % 2 == 1, 1.0, -1.0).astype(np.float32)


def init_net(arch, d, K, seed, out_scale=None):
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
    return hs[-1] @ P['a'], hs, zs


def grads(P, X, y, loss='logistic', R_override=None):
    """Ascent directions (minus loss gradients) for all layers. loss: 'logistic' or 'corr' (residue = y/2)."""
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


def align(W1, T):
    Wn = W1 / np.linalg.norm(W1, axis=1, keepdims=True); C = Wn @ T['U'].T
    node = np.abs(C).max(0)
    mode = np.abs(C @ T['V'][:-1].T).max(0)              # per eigenvector (+/- separately)
    mode_up = np.maximum(mode[0::2], mode[1::2])          # per upper node
    return node, mode_up


def adam_train(P, X, y, Xte, yte, T, lr=1e-3, bs=64, epochs=30, seed=0, log_steps=(), log_every_epoch=True, train_out=True, wd=0.0, wd_decoupled=0.0):
    g = np.random.default_rng(5000 + seed)
    params = P['W'] + [P['a']]
    m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
    b1, b2, eps, t = 0.9, 0.999, 1e-8, 0
    log = []
    def rec(ep):
        f = forward(P, Xte)[0]; node, mode = align(P['W'][0], T)
        log.append(dict(t=t, epoch=ep, test_acc=float((np.sign(f) == yte).mean()), node=node, mode=mode))
    rec(0)
    N = len(X)
    for ep in range(1, epochs + 1):
        perm = g.permutation(N)
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            gW, ga, _ = grads(P, X[idx], y[idx])
            gs = gW + ([ga] if train_out else [np.zeros_like(ga)])
            if wd: gs = [gk - wd * p for gk, p in zip(gs, params)]
            t += 1
            for k, (p, gk) in enumerate(zip(params, gs)):
                m[k] = b1 * m[k] + (1 - b1) * gk; v[k] = b2 * v[k] + (1 - b2) * gk * gk
                p += lr * (m[k] / (1 - b1 ** t)) / (np.sqrt(v[k] / (1 - b2 ** t)) + eps)   # ascent on -loss
                if wd_decoupled: p *= (1 - lr * wd_decoupled)
            if t in log_steps: rec(ep - 1 + s / N)
        if log_every_epoch: rec(ep)
    return log
