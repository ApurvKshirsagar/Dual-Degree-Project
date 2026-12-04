"""Aligned plots and event times from the measured trajectories (results/traj_d*_s*.npz).

Writes figures/*.png|pdf, results/summary.json and results/trajectory_long.csv (raw per-checkpoint values).
"""
import glob, json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES, FIG = os.path.join(HERE, 'results'), os.path.join(HERE, 'figures')
os.makedirs(FIG, exist_ok=True)
D, M = 4, 15
lvl = np.floor(np.log2(np.arange(M) + 1)).astype(int)

runs = {}
for f in sorted(glob.glob(os.path.join(RES, 'traj_d*_s*.npz'))):
    z = np.load(f); dep = int(f.split('_d')[1].split('_')[0]); s = int(f.split('_s')[-1].split('.')[0])
    runs[(dep, s)] = {k: z[k] for k in z.files}
depths = sorted({k[0] for k in runs}); seeds = sorted({k[1] for k in runs})
print('runs:', len(runs), 'depths', depths, 'seeds', seeds)

def series(r):
    sc = r['split_cos']; mc = r['mode_cos']
    a, b = r['alpha_final_root_neuron'], r['beta_final_root_neuron']
    off0 = r['offtree_norm'][0]
    return dict(
        step=r['step'], epoch=r['epoch'],
        train_loss=r['train_loss'], test_loss=r['test_loss'], train_acc=r['train_acc'], test_acc=r['test_acc'],
        root=sc[:, 0], lvl1=np.median(sc[:, lvl == 1], 1), lvl2=np.median(sc[:, lvl == 2], 1), term=np.median(sc[:, lvl == 3], 1),
        chat=r['chat_cos'], root_mode=np.maximum(mc[:, 0], mc[:, 1]),
        purity=a ** 2 / (a ** 2 + b ** 2), alpha=np.abs(a), beta=np.abs(b),
        captured=(sc > 0.8).sum(1), cap_upper=(sc[:, :7] > 0.8).sum(1), cap_term=(sc[:, 7:] > 0.8).sum(1),
        offtree_rel=np.median(r['offtree_norm'] / off0, 1), tree_norm=np.median(r['tree_norm'], 1),
        offtree=np.median(r['offtree_norm'], 1),
        offtree_frac=np.median(r['offtree_norm'] / np.sqrt(r['offtree_norm'] ** 2 + r['tree_norm'] ** 2), 1),
        tree_rel=np.median(r['tree_norm'] / r['tree_norm'][0], 1),
    )

S = {k: series(r) for k, r in runs.items()}

# ---- raw long-form CSV
with open(os.path.join(RES, 'trajectory_long.csv'), 'w') as fh:
    keys = [k for k in S[next(iter(S))] if k not in ('step',)]
    fh.write('depth,seed,step,' + ','.join(keys) + '\n')
    for (dep, s), ser in sorted(S.items()):
        for i in range(len(ser['step'])):
            fh.write(f'{dep},{s},{int(ser["step"][i])},' + ','.join(f'{float(ser[k][i]):.6g}' for k in keys) + '\n')

# ---- event times (first checkpoint at which a condition holds), per run
def first(step, cond):
    idx = np.flatnonzero(cond)
    return int(step[idx[0]]) if len(idx) else None

events = {}
for (dep, s), ser in S.items():
    st = ser['step']
    events[(dep, s)] = dict(
        chat_peak_step=int(st[np.argmax(ser['chat'])]), chat_peak=float(ser['chat'].max()),
        chat_final=float(ser['chat'][-1]),
        test_acc_above_0p7=first(st, ser['test_acc'] > 0.7),
        root_mode_ge_0p8=first(st, ser['root_mode'] > 0.8),
        root_captured=first(st, ser['root'] > 0.8),
        root_split_overtakes_mode=first(st, (ser['root'] > ser['root_mode']) & (np.cumsum(ser['root_mode'] > 0.8) > 0)),
        first_terminal_captured=first(st, ser['cap_term'] > 0),
        all_upper_captured=first(st, ser['cap_upper'] == 7),
        final_captured=int(ser['captured'][-1]), final_test_acc=float(ser['test_acc'][-1]),
        final_offtree_rel=float(ser['offtree_rel'][-1]), final_offtree_frac=float(ser['offtree_frac'][-1]), final_tree_rel=float(ser['tree_rel'][-1]), final_purity=float(ser['purity'][-1]),
        max_root_mode_before_capture=None,
    )
    ipk = int(np.argmax(ser['root_mode']))
    events[(dep, s)]['root_mode_peak'] = float(ser['root_mode'][ipk]); events[(dep, s)]['root_mode_peak_step'] = int(st[ipk])
    events[(dep, s)]['root_split_at_mode_peak'] = float(ser['root'][ipk])
    events[(dep, s)]['loss_at_chat_peak'] = float(ser['test_loss'][np.argmax(ser['chat'])])
    events[(dep, s)]['acc_at_chat_peak'] = float(ser['test_acc'][np.argmax(ser['chat'])])
    rc = events[(dep, s)]['root_captured']
    if rc is not None:
        m = st <= rc
        events[(dep, s)]['max_root_mode_before_capture'] = float(ser['root_mode'][m].max())
        events[(dep, s)]['root_split_at_capture'] = float(ser['root'][st == rc][0])
        events[(dep, s)]['root_mode_at_capture'] = float(ser['root_mode'][st == rc][0])

summary = {'runs': {f'd{d}_s{s}': e for (d, s), e in sorted(events.items())}}
agg = {}
for dep in depths:
    E = [events[(dep, s)] for s in seeds if (dep, s) in events]
    def med(k):
        v = [e[k] for e in E if e.get(k) is not None]
        return dict(median=float(np.median(v)) if v else None, n=len(v), of=len(E), values=v)
    agg[f'depth{dep}'] = {k: med(k) for k in E[0] if k not in ()}
summary['by_depth'] = agg
json.dump(summary, open(os.path.join(RES, 'summary.json'), 'w'), indent=1, default=float)

# ---- plotting helpers
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'font.family': 'DejaVu Sans'})
NAVY, TEAL, ROOT, UP, TERM, MIX, PUR, GRAY = '#0D2137', '#1B7F79', '#1E40AF', '#3B82F6', '#B45309', '#5B3E9A', '#1E7B4A', '#64748B'

def band(ax, dep, key, color, label, ls='-', lw=1.8, start=1):
    ser = [S[(dep, s)] for s in seeds if (dep, s) in S]
    m = ser[0]['step'] >= start
    x = ser[0]['step'][m]
    Y = np.array([s_[key][m] for s_ in ser])
    ax.plot(x, np.median(Y, 0), color=color, ls=ls, lw=lw, label=label)
    if len(ser) > 1: ax.fill_between(x, Y.min(0), Y.max(0), color=color, alpha=0.15, lw=0)

def fig_main(dep):
    fig, ax = plt.subplots(5, 1, figsize=(7.2, 10.5), sharex=True, gridspec_kw=dict(hspace=0.12))
    band(ax[0], dep, 'train_loss', NAVY, 'train (32k subset)'); band(ax[0], dep, 'test_loss', TEAL, 'test', ls='--')
    ax[0].set_ylabel('logistic loss'); ax[0].legend(frameon=False, fontsize=8)
    band(ax[1], dep, 'test_acc', TEAL, 'test accuracy'); band(ax[1], dep, 'train_acc', NAVY, 'train accuracy', ls='--')
    ax[1].set_ylabel('accuracy'); ax[1].legend(frameon=False, fontsize=8)
    for k, c, l in [('root', ROOT, 'root split'), ('lvl1', UP, 'level-1 splits (median)'), ('lvl2', '#93C5FD', 'level-2 splits (median)'),
                    ('term', TERM, 'terminal splits (median)'), ('chat', GRAY, 'ĉ (constant terminal direction)')]:
        band(ax[2], dep, k, c, l, ls=':' if k == 'chat' else '-')
    ax[2].axhline(0.8, color='k', lw=0.8, ls=':'); ax[2].set_ylabel('best |cos| over\nfirst-layer neurons'); ax[2].legend(frameon=False, fontsize=7.5, ncol=2)
    band(ax[3], dep, 'root', ROOT, 'root split  e₀'); band(ax[3], dep, 'root_mode', MIX, 'root mixture  v₀±', ls='--')
    band(ax[3], dep, 'purity', PUR, 'purity α²/(α²+β²) of final root neuron (from step 200)', ls='-.', start=200)
    ax[3].axhline(0.8, color='k', lw=0.8, ls=':'); ax[3].axhline(1 / np.sqrt(2), color='k', lw=0.6, ls='-.')
    ax[3].set_ylabel('root'); ax[3].legend(frameon=False, fontsize=7.5)
    band(ax[4], dep, 'captured', NAVY, 'splits captured (of 15)')
    a2 = ax[4].twinx(); band(a2, dep, 'offtree_frac', GRAY, 'off-tree share of weight norm (median neuron)', ls='--')
    a2.set_ylabel('off-tree share ‖w⊥‖/‖w‖', color=GRAY); a2.set_ylim(0, 1); a2.spines['right'].set_visible(True)
    ax[4].set_ylabel('captured'); ax[4].set_xlabel('Adam step (log scale; 2,000 steps = 1 epoch)')
    h1, l1 = ax[4].get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels(); ax[4].legend(h1 + h2, l1 + l2, frameon=False, fontsize=7.5, loc='center left')
    ax[4].set_xscale('log')
    for a in ax: a.axvline(2000, color='#CBD5E1', lw=0.8)
    ax[0].set_title(f'{dep} hidden layer{"s" if dep > 1 else ""}: median and range over {len(seeds)} seeds', fontsize=11)
    for ext in ('png', 'pdf'): fig.savefig(os.path.join(FIG, f'trajectory_depth{dep}.{ext}'), dpi=200, bbox_inches='tight')
    plt.close(fig)

def fig_depth():
    cols = {1: '#94A3B8', 2: TEAL, 3: NAVY}
    fig, ax = plt.subplots(2, 3, figsize=(11, 5.6), sharex=True)
    for dep in depths:
        for a, k, lab in [(ax[0, 0], 'test_loss', 'test logistic loss'), (ax[0, 1], 'test_acc', 'test accuracy'), (ax[0, 2], 'captured', 'splits captured (of 15)'),
                          (ax[1, 0], 'root', 'root split: best |cos|'), (ax[1, 1], 'term', 'terminal splits: median best |cos|'), (ax[1, 2], 'chat', 'ĉ: best |cos|')]:
            band(a, dep, k, cols[dep], f'{dep} hidden'); a.set_title(lab, fontsize=10)
    for a in ax[1]: a.axhline(0.8, color='k', lw=0.8, ls=':'); a.set_xlabel('Adam step (log)')
    for a in ax.ravel(): a.set_xscale('log')
    ax[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(f'Depth comparison (Adam, lr 1e-3, batch 64, width 40, median and range over {len(seeds)} seeds)', fontsize=11)
    fig.tight_layout()
    for ext in ('png', 'pdf'): fig.savefig(os.path.join(FIG, f'trajectory_depth_comparison.{ext}'), dpi=200, bbox_inches='tight')
    plt.close(fig)

def fig_slide(dep=3):
    """Compact version for the presentation, with event times measured from the runs (median over seeds)."""
    E = agg[f'depth{dep}']
    ev = [(E['chat_peak_step']['median'], 'ĉ peaks'), (E['root_mode_peak_step']['median'], 'root mixture peaks'),
          (E['root_captured']['median'], 'root captured'), (E['root_split_overtakes_mode']['median'], 'split overtakes mixture'),
          (E['all_upper_captured']['median'], 'all upper splits captured')]
    plt.rcParams.update({'font.size': 12})
    B = lambda a_, *args, **kw: band(a_, dep, *args, **kw)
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
    for ext in ('png', 'pdf'): fig.savefig(os.path.join(FIG, f'trajectory_slide_depth{dep}.{ext}'), dpi=220, bbox_inches='tight')
    plt.close(fig)
    return ev

for dep in depths: fig_main(dep)
fig_depth(); EV = fig_slide(3); json.dump([[float(a), b] for a, b in EV], open(os.path.join(RES, 'slide_events_depth3.json'), 'w'))
for dep in depths:
    a = agg[f'depth{dep}']
    print(dep, {k: (round(v['median'], 3) if v['median'] is not None else None, f"{v['n']}/{v['of']}") for k, v in a.items()})
