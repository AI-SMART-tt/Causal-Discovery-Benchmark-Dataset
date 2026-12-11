"""R2-5 held-out benchmark: every analysis of the pre-specified plan (analysis_plan_R2-5.md), in the plan's order.
Usage:  python heldout_analysis.py <work dir> <results_heldout.csv> <posthoc prefix> <out dir>
Reads   the per-run results of heldout_eval.py, the two files of heldout_posthoc.py and the LLM records in <work dir>/priors/blind
Writes  <out dir>/R2-5_report.md and one CSV per table. Nothing else is touched.
Implementation choices that the plan leaves open are fixed in Amendment 2 of the plan, written before any held-out result was seen."""
import sys, json, re
from pathlib import Path
import numpy as np, pandas as pd
from scipy import __version__ as SCIPY_VERSION
from scipy.stats import wilcoxon, spearmanr

WORK, RES, PRE, OUT = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
OUT.mkdir(parents=True, exist_ok=True)
EXPECTED = ['hepar2', 'win95pts', 'hailfinder', 'water']
NS, SEEDS = [250, 500, 1000, 5000, 10000], [0, 1, 2, 3, 4]
LV = ['0.0', '0.15', '0.3', '0.5', '0.75', '1.0', 'rev']
LVN = {'GPT': 'GPT', '0.0': 'rho=0', '0.15': 'rho=0.15', '0.3': 'rho=0.3', '0.5': 'rho=0.5', '0.75': 'rho=0.75', '1.0': 'random', 'rev': 'reversed'}
AL = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
ALIASES = {'hepar2': ['hepar'], 'win95pts': ['win95', 'windows95'], 'hailfinder': ['hailfinder'], 'water': ['water']}
CFG = ['dataset', 'n', 'seed']
NB, ALPHA = 10000, 0.05
REPORT = []

def say(s=''):
    REPORT.append(s); print(s)

def fmt(v, f='{:.3f}'):
    if isinstance(v, (bool, np.bool_)): return 'yes' if v else 'no'
    if isinstance(v, (int, np.integer)): return str(v)
    if isinstance(v, (float, np.floating)): return '' if np.isnan(v) else f.format(v)
    return str(v)

def md(df, f='{:.3f}'):
    df = df.reset_index().astype(object)
    out = ['| ' + ' | '.join(str(c) for c in df.columns) + ' |', '|' + '---|' * len(df.columns)]
    for r in df.itertuples(index=False):
        out.append('| ' + ' | '.join(fmt(v, '{:.3g}' if c in ('p', 'p_holm') else f) for c, v in zip(df.columns, r)) + ' |')
    return '\n'.join(out)

def table(df, name, f='{:.3f}'):
    df.to_csv(OUT / f'{name}.csv')
    say(md(df, f)); say()

def load(path):
    d = pd.read_csv(path, low_memory=False, dtype={'rho': str})
    d['rho'] = d['rho'].fillna('')
    return d

R = load(RES)
Q = load(f'{PRE}_runs.csv')
V = pd.read_csv(f'{PRE}_votes.csv')
F = pd.concat([R, Q[Q.method != 'data']], ignore_index=True)
F['lvl'] = np.where(F.prior == 'corrupt', F.rho, np.where(F.prior == 'gpt', 'GPT', F.prior))
NETS = sorted(R.dataset.unique())
COLL = dict(R[['dataset', 'collection']].drop_duplicates().values)

say('# R2-5 held-out benchmark: results of the pre-specified analysis')
say()
say(f'Analysis environment: Python {sys.version.split()[0]}, numpy {np.__version__}, pandas {pd.__version__}, scipy {SCIPY_VERSION}.')
say()
INS = len(REPORT)
SUMMARY = []

# ---------------------------------------------------------------- 0. completeness and consistency
say('## 0. Completeness and consistency checks')
say()
grid = R[R.method == 'data'].groupby(['dataset', 'n']).seed.nunique().unstack()
table(grid, 'T0_configurations', '{:.0f}')
missing_nets = [x for x in EXPECTED if x not in NETS]
present = set(map(tuple, R[R.method == 'data'][CFG].drop_duplicates().values))
missing_cfg = [(d, n, s) for d in EXPECTED for n in NS for s in SEEDS if (d, n, s) not in present]
say(f'- Networks in the results: {", ".join(NETS)}. Missing networks from the plan: {", ".join(missing_nets) if missing_nets else "none"}.')
say(f'- Configurations: {len(present)} present; {len(missing_cfg)} of the {len(EXPECTED) * len(NS) * len(SEEDS)} planned configurations are missing.')
runs_per_cfg = R[R.method == 'data'].groupby(CFG).base.nunique()
say(f'- Base learners per configuration: min {runs_per_cfg.min()}, max {runs_per_cfg.max()}.')
k7 = ['dataset', 'n', 'seed', 'base', 'prior', 'rho', 'rep']
chk = R[R.method == 'arc'][k7 + ['f1']].merge(Q[Q.method == 'arc_k4'][k7 + ['f1']], on=k7, suffixes=('_eval', '_posthoc'))
say(f'- ARC computed by heldout_eval.py and by heldout_posthoc.py (k = 4): {len(chk)} matched runs, largest |F1 difference| = {(chk.f1_eval - chk.f1_posthoc).abs().max():.2e}.')
dchk = R[R.method == 'data'][['dataset', 'n', 'seed', 'base', 'f1']].merge(Q[Q.method == 'data'][['dataset', 'n', 'seed', 'base', 'f1']], on=['dataset', 'n', 'seed', 'base'])
say(f'- Data-only F1 in both files: largest difference = {(dchk.f1_x - dchk.f1_y).abs().max():.2e}.')
say()

# ---------------------------------------------------------------- helpers for paired comparisons
def runs(method, lvl):
    q = F[F.method == method]
    if method == 'data': return q[['dataset', 'n', 'seed', 'base', 'f1', 'shd', 'orient_acc']].assign(rep=0)
    return q[q.lvl == lvl][['dataset', 'n', 'seed', 'base', 'rep', 'f1', 'shd', 'orient_acc']]

def cfg_diff(m1, m2, lvl, col='f1', lvl2=None):
    """Configuration-level paired difference m1 - m2: per run (base learner, corruption replicate), then averaged."""
    a, b = runs(m1, lvl), runs(m2, lvl if lvl2 is None else lvl2)
    on = ['dataset', 'n', 'seed', 'base'] + ([] if 'data' in (m1, m2) or lvl2 is not None else ['rep'])
    x = a.merge(b, on=on, suffixes=('_1', '_2'))
    x['d'] = x[f'{col}_1'] - x[f'{col}_2']
    return x.groupby(CFG).d.mean()

def boot_ci(d, seed=0):
    rng = np.random.default_rng(seed)
    tot, N = np.zeros(NB), 0
    for _, g in d.groupby(level='dataset'):
        v = g.values; k = len(v)
        tot += v[rng.integers(0, k, size=(NB, k))].sum(axis=1); N += k
    m = tot / N
    return np.percentile(m, 2.5), np.percentile(m, 97.5)

def p_greater(d, margin=0.0):
    x = d.values + margin
    return 1.0 if np.all(x == 0) else wilcoxon(x, alternative='greater').pvalue

def p_two(d):
    return 1.0 if np.all(d.values == 0) else wilcoxon(d.values).pvalue

def holm(p):
    p = np.asarray(p, float); m = len(p); adj = np.empty(m); run = 0.0
    for i, j in enumerate(np.argsort(p)):
        run = max(run, min(1.0, (m - i) * p[j])); adj[j] = run
    return adj

def compare(label, m1, m2, lvl, margin=0.0, one_sided=True, lvl2=None):
    d = cfg_diff(m1, m2, lvl, lvl2=lvl2)
    if d.empty: return dict(test=label, comparison=f'{m1} - {m2}', level=LVN.get(lvl, lvl), configs=0)
    lo, hi = boot_ci(d)
    net = d.groupby(level='dataset').mean()
    cmp_ = f'{m1} - {m2}' if lvl2 is None else f'{m1} ({LVN.get(lvl, lvl)}) - {m2} ({LVN.get(lvl2, lvl2)})'
    row = dict(test=label, comparison=cmp_, level=LVN.get(lvl, lvl), margin=-margin if margin else 0.0, configs=len(d),
               mean_diff=d.mean(), mean_above_margin=bool(d.mean() > -margin), ci_low=lo, ci_high=hi,
               p=p_greater(d, margin) if one_sided else p_two(d),
               nets_diff_pos=int((net > 0).sum()), nets_above_margin=int((net > -margin).sum()), nets=len(net))
    for k, v in net.items(): row[f'net_{k}'] = v
    return row

# ---------------------------------------------------------------- 1. main F1 table
say('## 1. Mean directed-edge F1 (all networks pooled)')
say()
say('Each cell averages every run: configuration x base learner (x corruption replicate). GPT = the five blind_full listings combined by mean rank.')
say()
MAIN = ['arc', 'boot_upd', 'boot_only', 'fixedw_0.8', 'soft', 'conflict', 'hard_skeleton', 'legacy_soft_c0.75', 'legacy_conflict_c0.55', 'legacy_soft_c0.55', 'arc_k2', 'arc_k1']
L8 = ['GPT'] + LV
t = F[F.lvl.isin(L8)].groupby(['method', 'lvl']).f1.mean().unstack().reindex(columns=L8)
t = t.reindex([m for m in MAIN if m in t.index])
t.loc['data'] = F[F.method == 'data'].f1.mean()
acc = F[(F.method == 'arc') & F.lvl.isin(L8)].groupby('lvl').prior_edge_acc.mean().reindex(L8)
t.loc['order edge accuracy'] = acc
t.columns = [LVN[c] for c in t.columns]
table(t, 'T1_mean_f1_pooled')
say('Per network (ARC, boot_upd, Soft and data-only):')
say()
pn = F[F.method.isin(['arc', 'boot_upd', 'legacy_soft_c0.75', 'soft']) & F.lvl.isin(L8)].groupby(['dataset', 'method', 'lvl']).f1.mean().unstack().reindex(columns=L8)
dn = F[F.method == 'data'].groupby('dataset').f1.mean()
pn = pn.reset_index()
pn = pd.concat([pn, pd.DataFrame({'dataset': dn.index, 'method': 'data', **{c: dn.values for c in L8}})]).set_index(['dataset', 'method']).sort_index()
pn.columns = [LVN[c] for c in pn.columns]
table(pn, 'T1b_mean_f1_by_network')

# ---------------------------------------------------------------- 2. confirmatory tests
say('## 2. Confirmatory hypotheses (Section 6): one-sided Wilcoxon signed-rank tests, Holm correction over the 11 tests')
say()
say('Unit: configuration (network x sample size x seed); the difference is averaged over the three base learners and, for corrupted orders, the two replicates. '
    'Non-inferiority with margin m is tested as superiority of (difference + m). CI: 95% bootstrap interval of the mean difference, resampling configurations within each network (10,000 resamples, seed 0).')
say()
T = [compare('H1a', 'arc', 'data', 'GPT'), compare('H1b', 'arc', 'boot_upd', 'GPT'), compare('H2', 'arc', 'soft', 'GPT', margin=0.02)]
for lv in ['0.75', '1.0', 'rev']: T.append(compare(f'H3a {LVN[lv]}', 'arc', 'legacy_soft_c0.75', lv))
for lv in ['0.75', '1.0', 'rev']: T.append(compare(f'H3b {LVN[lv]}', 'arc', 'boot_upd', lv, margin=0.05))
for lv in ['0.0', '0.15']: T.append(compare(f'H4 {LVN[lv]}', 'arc', 'legacy_soft_c0.75', lv, margin=0.02))
T = pd.DataFrame(T).set_index('test')
T['p_holm'] = holm(T.p.values)
T['passed'] = T.p_holm < ALPHA
show = T[['comparison', 'level', 'margin', 'configs', 'mean_diff', 'ci_low', 'ci_high', 'p', 'p_holm', 'passed', 'mean_above_margin', 'nets_diff_pos', 'nets_above_margin', 'nets']].copy()
table(show, 'T2_confirmatory')
say('Per-network mean differences:')
say()
table(T[[c for c in T.columns if c.startswith('net_')]], 'T2b_confirmatory_by_network')
for tn, r in T.iterrows():
    SUMMARY.append(f'- {tn} ({r.comparison}, {r.level}' + (f', margin {r.margin:.2f}' if r.margin else '') + f'): mean difference {r.mean_diff:+.3f} '
                   f'[{r.ci_low:+.3f}, {r.ci_high:+.3f}], Holm p = {r.p_holm:.3g}, {"passed" if r.passed else "not passed"}; networks above the margin {r.nets_above_margin}/{r.nets}.')
g3 = F[(F.lvl == 'GPT') & F.method.isin(['soft', 'conflict', 'hard_skeleton'])].pivot_table(index=['dataset', 'n', 'seed', 'base'], columns='method', values='f1')
if {'soft', 'conflict', 'hard_skeleton'} <= set(g3.columns):
    same = float(max((g3.soft - g3.conflict).abs().max(), (g3.soft - g3.hard_skeleton).abs().max()))
    say(f'With the GPT prior, Soft, Conflict and Hard differ by at most {same:.2e} in F1 on any run' + (' (identical outputs).' if same < 1e-12 else '.'))
say(f'Passed after Holm correction: {int(T.passed.sum())} of {len(T)}. ' + ('Failed: ' + ', '.join(T.index[~T.passed]) + '.' if (~T.passed).any() else 'No test failed.'))
dis = T.index[T.passed != T.mean_above_margin]
say('The signed-rank test concerns the location of the paired differences, not their mean. ' + (
    'It disagrees with the sign of (mean difference + margin) for: ' + ', '.join(dis) + '; both are reported.' if len(dis) else 'For every test it agrees with the sign of (mean difference + margin).'))
say()
say('Reported alongside H2 (descriptive, two-sided Wilcoxon, no correction):')
say()
H2b = pd.DataFrame([compare('H2 Hard', 'arc', 'hard_skeleton', 'GPT', one_sided=False), compare('H2 Conflict', 'arc', 'conflict', 'GPT', one_sided=False)]).set_index('test')
table(H2b[['comparison', 'level', 'configs', 'mean_diff', 'ci_low', 'ci_high', 'p', 'nets_diff_pos', 'nets']], 'T2c_H2_alongside')

# ---------------------------------------------------------------- 3. H5 anchor calibration
say('## 3. H5: HC-BIC (anchor) calibration on the held-out runs')
say()
BINS = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
BLAB = ['[0, 0.2]', '(0.2, 0.4]', '(0.4, 0.6]', '(0.6, 0.8]', '(0.8, 1]']
def binned(x): return pd.cut(x.abs(), BINS, labels=BLAB, include_lowest=True)
def calib(v, src):
    nz = v[v[src] != 0].copy()
    nz['bin'] = binned(nz[src])
    return nz.groupby('bin', observed=False)[src].agg(accuracy=lambda s: (s > 0).mean() if len(s) else np.nan, votes='size')
c = calib(V, 'x_hc')
c.index = c.index.astype(str)
table(c, 'T3_H5_hc_calibration')
ne = c[c.votes > 0].accuracy.values
mono = bool(np.all(ne[1:] >= ne[:-1] - 0.02)) if len(ne) > 1 else False
top = c.accuracy.iloc[-1]
say(f'- Non-decreasing across non-empty bins (tolerance 0.02): {"met" if mono else "not met"}.')
say(f'- Top-bin accuracy {fmt(top)} (criterion >= 0.85): {"met" if (not np.isnan(top) and top >= 0.85) else "not met"}.')
say(f'- H5 overall: {"met" if (mono and not np.isnan(top) and top >= 0.85) else "not met"}.')
SUMMARY.append(f'- H5 (anchor calibration): {"met" if (mono and not np.isnan(top) and top >= 0.85) else "not met"}; top-bin HC-BIC accuracy {fmt(top)}, non-decreasing: {"yes" if mono else "no"}.')
say()
cn = V[V.x_hc != 0].assign(bin=lambda x: binned(x.x_hc)).groupby(['dataset', 'bin'], observed=False).x_hc.apply(lambda s: (s > 0).mean() if len(s) else np.nan).unstack()
cn.columns = cn.columns.astype(str)
say('By network (descriptive):'); say()
table(cn, 'T3b_hc_calibration_by_network')
cs = V[V.x_hc != 0].assign(bin=lambda x: binned(x.x_hc)).groupby(['n', 'bin'], observed=False).x_hc.apply(lambda s: (s > 0).mean() if len(s) else np.nan).unstack()
cs.columns = cs.columns.astype(str)
say('By sample size (descriptive):'); say()
table(cs, 'T3c_hc_calibration_by_n')

# ---------------------------------------------------------------- 4. secondary analyses
say('## 4. Secondary analyses (Section 7, descriptive)')
say()
say('### S1. Pretraining exposure (recognition probe) and prior quality')
say()
def norm(s): return re.sub(r'[^a-z0-9]', '', str(s).lower())
rows = []
for net in NETS:
    d = WORK / 'priors' / 'blind' / COLL[net] / net
    pf = d / 'gpt-5.4-mini__probe__perm0.json'
    r = dict(network=net)
    if pf.exists():
        pr = json.loads(pf.read_text(encoding='utf-8'))
        name_ok = any(a in norm(pr.get('benchmark_name', '')) for a in ALIASES.get(net, [norm(net)]))
        cov = pr.get('recall_coverage', '')
        cov = float(cov) if cov not in ('', None) else 0.0
        r.update(recognized=bool(pr.get('recognized', False)), benchmark_name=pr.get('benchmark_name', ''), stated_confidence=pr.get('confidence', ''),
                 recalled_edges=len(pr.get('recalled_edges', []) or []), recall_precision=pr.get('recall_precision', ''), recall_coverage=cov,
                 named_correctly=name_ok, exposure_confounded=bool(name_ok or cov >= 0.5))
    else:
        r.update(recognized='no record', exposure_confounded=np.nan)
    for mode in ['blind_full', 'blind_names', 'anon_full', 'named_full']:
        accs = [json.loads(f.read_text(encoding='utf-8')).get('direct_edge_accuracy', np.nan) for f in sorted(d.glob(f'gpt-5.4-mini__{mode}__perm*.json'))]
        accs = [float(a) for a in accs if a not in ('', None)]
        r[f'acc_{mode}'] = np.mean(accs) if accs else np.nan; r[f'listings_{mode}'] = len(accs)
    for pn_ in ['GPT', 'gpt_names', 'gpt_rankonly']:
        q = F[(F.method == 'arc') & (F.lvl == pn_) & (F.dataset == net)]
        r[f'consensus_acc_{pn_}'] = q.prior_edge_acc.mean() if len(q) else np.nan
    rows.append(r)
S1 = pd.DataFrame(rows).set_index('network')
table(S1, 'T4_S1_probe_and_prior_quality')
conf_nets = [n for n in NETS if 'exposure_confounded' in S1 and S1.loc[n, 'exposure_confounded'] == True]
say(f'- Exposure-confounded networks (named correctly, or at least 50% of true edges recalled): {", ".join(conf_nets) if conf_nets else "none"}. '
    'Their GPT-prior results are labeled as possibly helped by memory; the corrupted-order arm does not use the LLM.')
clean = [n for n in NETS if n not in conf_nets]
SUMMARY.append(f'- S1 exposure-confounded networks: {", ".join(conf_nets) if conf_nets else "none"}.')
if conf_nets and clean:
    say(f'- GPT-prior comparisons restricted to the other networks ({", ".join(clean)}), descriptive:')
    for m2 in ['data', 'boot_upd', 'soft']:
        d = cfg_diff('arc', m2, 'GPT'); d = d[d.index.get_level_values('dataset').isin(clean)]
        if len(d): say(f'  - ARC - {m2}: {d.mean():+.3f} over {len(d)} configurations, one-sided Wilcoxon p = {p_greater(d, 0.02 if m2 == "soft" else 0.0):.3g}' + (' (margin 0.02)' if m2 == 'soft' else ''))
say()

say('### S2 and S3. Descriptions against names only; mean rank with and without pairwise support')
say()
rows = []
for lab, alt in [('S2: GPT (descriptions) - names only', 'gpt_names'), ('S3: GPT (with pairwise support) - rank only', 'gpt_rankonly')]:
    if (F.lvl == alt).any():
        rows.append(compare(lab, 'arc', 'arc', 'GPT', one_sided=False, lvl2=alt))
for alt in ['gpt_names', 'gpt_rankonly']:
    if (F.lvl == alt).any():
        rows.append(compare(f'ARC - data-only ({alt})', 'arc', 'data', alt, one_sided=False))
        rows.append(compare(f'ARC - boot_upd ({alt})', 'arc', 'boot_upd', alt, one_sided=False))
if rows:
    S23 = pd.DataFrame(rows).set_index('test')
    table(S23[['comparison', 'level', 'configs', 'mean_diff', 'ci_low', 'ci_high', 'p', 'nets_diff_pos', 'nets']], 'T5_S2_S3_prior_variants')
pv = F[F.method.isin(['arc', 'boot_upd', 'soft']) & F.lvl.isin(['GPT', 'gpt_names', 'gpt_rankonly'])].groupby(['method', 'lvl']).f1.mean().unstack()
pv.loc['order edge accuracy'] = F[(F.method == 'arc') & F.lvl.isin(['GPT', 'gpt_names', 'gpt_rankonly'])].groupby('lvl').prior_edge_acc.mean()
table(pv, 'T5b_prior_variants_mean_f1')

say('### S4. Does the gate know the order\'s quality?')
say()
a = Q[(Q.method == 'arc_k4') & Q.prior.isin(['gpt', 'corrupt'])].copy()
a['lvl'] = np.where(a.prior == 'gpt', 'GPT', a.rho)
a['flag'] = a.neff_llm < 4
rows = []
for f_, q in a.groupby('flag'):
    rows.append(dict(evidence='n_eff < 4 (flagged)' if f_ else 'n_eff >= 4', runs=len(q), spearman_aL_vs_acc=spearmanr(q.rel_llm, q.prior_edge_acc).correlation if q.prior_edge_acc.nunique() > 1 else np.nan,
                     mean_abs_aL_minus_acc=(q.rel_llm - q.prior_edge_acc).abs().mean()))
table(pd.DataFrame(rows).set_index('evidence'), 'T6_S4_reliability_vs_accuracy')
lv4 = a.groupby(['lvl', 'flag']).agg(runs=('rel_llm', 'size'), a_L=('rel_llm', 'mean'), order_acc=('prior_edge_acc', 'mean'), neff=('neff_llm', 'median')).unstack()
lv4 = lv4.reindex(L8)
lv4.index = pd.Index([LVN[i] for i in lv4.index], name='level')
lv4.columns = [f'{x}|{"flagged" if y else "not flagged"}' for x, y in lv4.columns]
table(lv4, 'T6b_S4_by_level')
bu = Q[(Q.method == 'boot_upd') & (Q.prior == 'corrupt') & (Q.rho == 'rev')][['dataset', 'n', 'seed', 'base', 'rep', 'f1']].rename(columns={'f1': 'f1_bu'})
rv = a[a.lvl == 'rev'].merge(bu, on=['dataset', 'n', 'seed', 'base', 'rep'])
loss = (rv.f1_bu - rv.f1).clip(lower=0)
say(f'- Reversed orders: {rv.flag.mean():.1%} of runs are flagged; they carry {loss[rv.flag].sum() / max(loss.sum(), 1e-12):.1%} of the total F1 loss of ARC against boot_upd. '
    f'Flagged runs: ARC {rv[rv.flag].f1.mean():.3f} vs boot_upd {rv[rv.flag].f1_bu.mean():.3f}; not flagged: ARC {rv[~rv.flag].f1.mean():.3f} vs boot_upd {rv[~rv.flag].f1_bu.mean():.3f}.')
say(f'- GPT prior: {a[a.lvl == "GPT"].flag.mean():.1%} of runs flagged; median n_eff {a[a.lvl == "GPT"].neff_llm.median():.2f}.')
say()

say('### S5. Regret against the matched fixed-weight family (best member chosen after the fact)')
say()
lt = F[F.lvl.isin(L8)].groupby(['method', 'lvl']).f1.mean().unstack()
fam = [f'fixedL_{x:g}' for x in AL]
rows = []
for lv_set, tag in [(LV, 'corruption levels'), (L8, 'corruption levels and GPT')]:
    best = lt.loc[fam, lv_set].max()
    for m in ['arc_k4', 'arc_k2', 'arc_k1', 'boot_upd'] + fam:
        reg = best - lt.loc[m, lv_set]
        rows.append(dict(levels=tag, method=m, max_regret=reg.max(), mean_regret=reg.mean(), worst_level=LVN[reg.idxmax()]))
S5 = pd.DataFrame(rows).set_index(['levels', 'method'])
table(S5, 'T7_S5_regret')
s5b = lt.loc[fam + ['arc_k4', 'arc_k2', 'arc_k1', 'boot_upd'], L8].copy(); s5b.columns = [LVN[x] for x in s5b.columns]
table(s5b, 'T7b_S5_fixed_family_f1')

say('### S6. Risk: runs below data-only')
say()
data = F[F.method == 'data'][['dataset', 'n', 'seed', 'base', 'f1']].rename(columns={'f1': 'f1_data'})
X = F[(F.method != 'data') & F.lvl.isin(L8)].merge(data, on=['dataset', 'n', 'seed', 'base'])
X['d'] = X.f1 - X.f1_data
X['m'] = X.method.replace({'legacy_soft_c0.75': 'soft*', 'legacy_conflict_c0.55': 'conflict*'})
X.loc[(X.lvl == 'GPT') & (X.method == 'soft'), 'm'] = 'soft*'
X.loc[(X.lvl == 'GPT') & (X.method == 'conflict'), 'm'] = 'conflict*'
RM = ['arc', 'arc_k2', 'arc_k1', 'boot_upd', 'boot_only', 'fixedw_0.8', 'soft*', 'conflict*']
X = X[X.m.isin(RM)]
below = X.groupby(['m', 'lvl']).d.apply(lambda s: (s < -0.005).mean()).unstack().reindex(index=RM, columns=L8)
p10 = X.groupby(['m', 'lvl']).d.quantile(0.10).unstack().reindex(index=RM, columns=L8)
below.columns = p10.columns = [LVN[x] for x in L8]
say('Share of runs more than 0.005 below data-only (soft* and conflict*: stated confidence with the GPT prior; c = 0.75 and c = 0.55 with corrupted orders):'); say()
table(below, 'T8_S6_share_below_data')
say('10th percentile of (method - data-only):'); say()
table(p10, 'T8b_S6_p10')

say('### S7. PC calibration and the estimated a_PC')
say()
cp = calib(V, 'x_pc'); cp.index = cp.index.astype(str)
table(cp, 'T9_S7_pc_calibration')
pc = Q[(Q.prior == 'gpt') & (Q.method == 'arc_k4')][['dataset', 'n', 'seed', 'base', 'rel_pc', 'real_pc']].merge(
    Q[(Q.prior == 'gpt') & (Q.method == 'boot_upd')][['dataset', 'n', 'seed', 'base', 'rel_pc_data']], on=['dataset', 'n', 'seed', 'base']).dropna(subset=['real_pc'])
rows = []
for col, lab in [('rel_pc', 'a_PC estimated by ARC (GPT prior)'), ('rel_pc_data', 'a_PC estimated from the data sources only')]:
    rows.append(dict(estimate=lab, runs=len(pc), mean_estimate=pc[col].mean(), mean_true=pc.real_pc.mean(), mean_overestimate=(pc[col] - pc.real_pc).mean(),
                     share_overestimated=(pc[col] > pc.real_pc).mean(), spearman=spearmanr(pc[col], pc.real_pc).correlation))
table(pd.DataFrame(rows).set_index('estimate'), 'T9b_S7_apc_vs_true')
pcn = pc.groupby('dataset').agg(a_PC_ARC=('rel_pc', 'mean'), a_PC_data=('rel_pc_data', 'mean'), true_PC_accuracy=('real_pc', 'mean'))
table(pcn, 'T9c_S7_apc_by_network')

# ---------------------------------------------------------------- 5. Amendment 1: S8
say('## 5. Amendment 1, S8: smaller shrinkage strength (descriptive; no Holm correction)')
say()
kt = F[F.method.isin(['arc_k4', 'arc_k2', 'arc_k1', 'boot_upd']) & F.lvl.isin(L8)].groupby(['method', 'lvl']).f1.mean().unstack().reindex(index=['arc_k4', 'arc_k2', 'arc_k1', 'boot_upd'], columns=L8)
kt.loc['data'] = F[F.method == 'data'].f1.mean()
kt.columns = [LVN[x] for x in kt.columns]
table(kt, 'T10_S8_k_mean_f1')
S8 = []
for kk in ['arc_k1', 'arc_k2']:
    S8.append(compare(f'{kk} - boot_upd > -0.02, random', kk, 'boot_upd', '1.0', margin=0.02))
    S8.append(compare(f'{kk} - boot_upd > -0.02, reversed', kk, 'boot_upd', 'rev', margin=0.02))
    S8.append(compare(f'{kk} - ARC(k=4) > -0.01, GPT', kk, 'arc_k4', 'GPT', margin=0.01))
    S8.append(compare(f'{kk} - ARC(k=4) > -0.03, rho=0', kk, 'arc_k4', '0.0', margin=0.03))
    S8.append(compare(f'{kk} - ARC(k=4) > -0.03, rho=0.15', kk, 'arc_k4', '0.15', margin=0.03))
S8 = pd.DataFrame(S8).set_index('test')
S8['expectation_met_by_mean'] = S8.mean_diff > S8.margin
S8['test_passed_unadjusted'] = S8.p < ALPHA
s8 = S8[['configs', 'mean_diff', 'ci_low', 'ci_high', 'p', 'expectation_met_by_mean', 'test_passed_unadjusted', 'nets_above_margin', 'nets']].copy()
table(s8, 'T10b_S8_tests')
say('The expectations of Amendment 1 were written for k = 1; the k = 2 rows are reported for completeness.')
for tn, r in S8.iterrows():
    if tn.startswith('arc_k1'):
        SUMMARY.append(f'- S8 {tn}: mean {r.mean_diff:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]; expectation met by the mean: {"yes" if r.expectation_met_by_mean else "no"}; unadjusted signed-rank p = {r.p:.3g}.')
say()

# ---------------------------------------------------------------- 6. exploratory variants and secondary metrics
say('## 6. Exploratory variants (Section 8; not used to change ARC or to support any claim)')
say()
EX = ['arc', 'arc_guard1', 'arc_guard1.645', 'arc_guard1.96', 'arc_a0L_0.5', 'fixedL_estPC', 'softboot_c0.55', 'softboot_c0.75', 'boot_only'] + [f'fixedw_{x:g}' for x in [0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]]
ex = F[F.method.isin(EX) & F.lvl.isin(L8)].groupby(['method', 'lvl']).f1.mean().unstack().reindex(index=[m for m in EX if m in set(F.method)], columns=L8)
ex.columns = [LVN[x] for x in ex.columns]
table(ex, 'T11_exploratory_mean_f1')
say('## 7. Secondary outcomes: SHD and orientation accuracy (mean over runs)')
say()
SM = ['arc', 'boot_upd', 'arc_k1', 'legacy_soft_c0.75', 'soft']
for col, nm in [('shd', 'T12_shd'), ('orient_acc', 'T12b_orientation_accuracy')]:
    s = F[F.method.isin(SM) & F.lvl.isin(L8)].groupby(['method', 'lvl'])[col].mean().unstack().reindex(index=[m for m in SM if m in set(F.method)], columns=L8)
    s.loc['data'] = F[F.method == 'data'][col].mean()
    s.columns = [LVN[x] for x in s.columns]
    say(f'{col}:'); say()
    table(s, nm, '{:.3f}' if col == 'orient_acc' else '{:.2f}')

REPORT[INS:INS] = ['## Summary', ''] + SUMMARY + ['']
(OUT / 'R2-5_report.md').write_text('\n'.join(REPORT) + '\n', encoding='utf-8')
print('wrote', OUT / 'R2-5_report.md')
