"""Measured training trajectory of standard ReLU networks on COB-ODT data.

Data, model and optimiser follow the report's standard runs (src/lib.py of the repository):
  x uniform on the unit sphere in R^100, depth-4 complete orthogonal balanced oblique tree (tree seed 1),
  128,000 training points (seed 3), 32,000 test points (seed 4);
  bias-free ReLU network, 40 units per hidden layer, 1/2/3 hidden layers, all layers trainable,
  logistic loss, Adam (lr 1e-3, betas 0.9/0.999, eps 1e-8), batch 64, no weight decay.

At log-spaced checkpoints (dense early) it records, for the first layer:
  loss / accuracy (train subset of 32,000 and test), best |cos| with every split,
  best |cos| with the constant terminal direction c-hat, best |cos| with every eigenmode v_i^+ and v_i^-,
  the root components alpha = w.u_0/|w| and beta = w.h0/|w| of the neuron that is most root-aligned
  at the end of training (tracked from initialisation) and of the currently most root-aligned neuron,
  tree / off-tree norms of every neuron, and the number of captured splits (|cos| > 0.8).

Usage:  python trajectory_experiment.py --depth 3 --seed 0 --epochs 30
Writes  results/traj_d{depth}_s{seed}.npz
"""
import argparse, os, sys, time, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '02_relu_feature_learning', 'src'))  # shared library
from lib import make_tree, sample, route, init_net, forward, grads  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--depth', type=int, default=3)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--epochs', type=int, default=30)
ap.add_argument('--lr', type=float, default=1e-3)
ap.add_argument('--bs', type=int, default=64)
ap.add_argument('--width', type=int, default=40)
ap.add_argument('--ntrain', type=int, default=128_000)
ap.add_argument('--ntest', type=int, default=32_000)
ap.add_argument('--nck', type=int, default=160, help='number of log-spaced checkpoints')
ap.add_argument('--out', default=os.path.join(HERE, 'results'))
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

d, D = 100, 4
T = make_tree(d, D)
U, Vm = T['U'].astype(np.float64), T['V'].astype(np.float64)       # U: M x d (rows = split normals)
M = T['M']
X = sample(args.ntrain, d, 3); y = route(X, T)
Xt = sample(args.ntest, d, 4); yt = route(Xt, T)
Xs, ys = X[:32_000], y[:32_000]                                  # fixed train subset for train loss / accuracy

# special directions in input space
Vin = Vm @ U                                    # rows: v_0^+, v_0^-, v_1^+, ..., c-hat  (unit vectors, orthonormal)
chat_in = Vin[-1]
first_term = 2 ** (D - 1) - 1
h0 = np.zeros(M); h0[first_term:first_term + 4] = 1; h0[first_term + 4:] = -1; h0 /= np.sqrt(8)
h0_in = h0 @ U                                  # root's terminal contrast in input space
u0 = U[0]

steps_per_epoch = int(np.ceil(args.ntrain / args.bs))
total = steps_per_epoch * args.epochs
ck = np.unique(np.concatenate([[0], np.round(np.logspace(0, np.log10(total), args.nck)).astype(int)]))
ck_set = set(ck.tolist())

P = init_net(args.depth, d, args.width, args.seed)
W0_init = P['W'][0].astype(np.float64).copy()

def logistic(f, yy):
    return float(np.mean(np.logaddexp(0.0, -yy * f)))

rec = {k: [] for k in ['step', 'epoch', 'train_loss', 'test_loss', 'train_acc', 'test_acc',
                       'split_cos', 'chat_cos', 'mode_cos', 'W1', 'tree_norm', 'offtree_norm']}

def record(step):
    f_te = forward(P, Xt)[0]; f_tr = forward(P, Xs)[0]
    W = P['W'][0].astype(np.float64)
    nrm = np.linalg.norm(W, axis=1, keepdims=True); Wn = W / nrm
    rec['step'].append(step); rec['epoch'].append(step / steps_per_epoch)
    rec['train_loss'].append(logistic(f_tr, ys)); rec['test_loss'].append(logistic(f_te, yt))
    rec['train_acc'].append(float((np.sign(f_tr) == ys).mean())); rec['test_acc'].append(float((np.sign(f_te) == yt).mean()))
    rec['split_cos'].append(np.abs(Wn @ U.T).max(0))              # best |cos| per split (M,)
    rec['chat_cos'].append(float(np.abs(Wn @ chat_in).max()))
    rec['mode_cos'].append(np.abs(Wn @ Vin[:-1].T).max(0))       # best |cos| per eigenmode (2|U|,)
    rec['W1'].append(W.astype(np.float32))                         # full first layer (40 x 100) for later analysis
    tree = W @ U.T                                                 # tree coordinates (K x M)
    rec['tree_norm'].append(np.linalg.norm(tree, axis=1))
    rec['offtree_norm'].append(np.sqrt(np.maximum((W ** 2).sum(1) - (tree ** 2).sum(1), 0)))

# Adam, as in lib.adam_train (ascent on -loss), all layers trainable
g = np.random.default_rng(5000 + args.seed)
params = P['W'] + [P['a']]
m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
b1, b2, eps = 0.9, 0.999, 1e-8
t = 0; t0 = time.time()
record(0)
for ep in range(args.epochs):
    perm = g.permutation(args.ntrain)
    for s in range(0, args.ntrain, args.bs):
        idx = perm[s:s + args.bs]
        gW, ga, _ = grads(P, X[idx], y[idx])
        t += 1
        for k, (p, gk) in enumerate(zip(params, gW + [ga])):
            m[k] = b1 * m[k] + (1 - b1) * gk; v[k] = b2 * v[k] + (1 - b2) * gk * gk
            p += args.lr * (m[k] / (1 - b1 ** t)) / (np.sqrt(v[k] / (1 - b2 ** t)) + eps)
        if t in ck_set: record(t)
    print(f'depth {args.depth} seed {args.seed} epoch {ep + 1}: test acc {rec["test_acc"][-1]:.4f}  '
          f'captured {(rec["split_cos"][-1] > 0.8).sum()}/15  ({time.time() - t0:.0f}s)', flush=True)

out = {k: np.array(vv) for k, vv in rec.items()}
# root neuron = most root-aligned at the end; its root components through training
Wall = out['W1'].astype(np.float64)                                # (C, K, d)
nrm = np.linalg.norm(Wall, axis=2)
alpha = (Wall @ u0) / nrm; beta = (Wall @ h0_in) / nrm             # (C, K)
kfin = int(np.argmax(np.abs(alpha[-1])))
out['root_neuron'] = np.array(kfin)
out['alpha_final_root_neuron'] = alpha[:, kfin]; out['beta_final_root_neuron'] = beta[:, kfin]
kcur = np.argmax(np.abs(alpha), axis=1)
out['alpha_current_root_neuron'] = alpha[np.arange(len(kcur)), kcur]; out['beta_current_root_neuron'] = beta[np.arange(len(kcur)), kcur]
out['W1_init'] = W0_init.astype(np.float32)
out['config'] = np.array(json.dumps(dict(vars(args), d=d, D=D, tree_seed=1, train_seed=3, test_seed=4,
                                          init='init_net (uniform, 1/sqrt(fan_in)), seed 1000+seed', batch_order_seed=5000 + args.seed,
                                          steps_per_epoch=steps_per_epoch, total_steps=total)))
np.savez_compressed(os.path.join(args.out, f'traj_d{args.depth}_s{args.seed}.npz'), **out)
print('saved', time.time() - t0, 's')
