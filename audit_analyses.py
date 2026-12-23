"""Audit analyses, reconstructed from the manuscript's Method section.
Usage: python audit_analyses.py diabetes.csv [main|factorial]   (no second argument = both)
"""
import sys, warnings
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from imblearn.over_sampling import RandomOverSampler, SMOTE
from scipy.optimize import minimize_scalar
from scipy.stats import mannwhitneyu, friedmanchisquare, t as tdist, norm
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier as RF, HistGradientBoostingClassifier as HGB
from sklearn.impute import KNNImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression as LR, SGDClassifier
from sklearn.metrics import roc_auc_score as auc, brier_score_loss as brier, roc_curve
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, RepeatedStratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier as MLP
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler
from xgboost import XGBClassifier
import shap
warnings.filterwarnings('ignore')
pd.set_option('display.width', 200)

ZERO = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
data = pd.read_csv(sys.argv[1]).drop_duplicates().reset_index(drop=True)
data[ZERO] = data[ZERO].replace(0, np.nan)
X, y = data.drop(columns='Outcome'), data['Outcome']

def iqr(df, keep_nan=False):
    for c in X.columns:  # sequential: quartiles recomputed after each variable
        q1, q3 = df[c].quantile([.25, .75]); r = q3 - q1
        m = df[c].between(q1 - 1.5*r, q3 + 1.5*r)
        df = df[m | df[c].isna()] if keep_nan else df[m]
    return df

FILTERS = {'none': lambda d: d, 'complete': lambda d: d.dropna(),
           'iqr_only': lambda d: iqr(d, True), 'iqr_complete': iqr}

def models():  # primary-pipeline settings
    return {'LR': LR(random_state=25), 'RF': RF(random_state=25),
            'SGD': SGDClassifier(loss='log_loss', random_state=25),
            'MLP': MLP((100,), max_iter=500, random_state=25),
            'HGB': cal_hgb(5)}

def cal_hgb(k):
    base = HGB(max_iter=150, max_depth=4, learning_rate=.05, l2_regularization=1., random_state=42)
    return make_pipeline(RobustScaler(), CalibratedClassifierCV(base, method='sigmoid',
        cv=StratifiedKFold(k, shuffle=True, random_state=42)))

def audit_model(name, weight=None):
    if name == 'LR': return LR(max_iter=2000, class_weight=weight, random_state=25)
    return RF(150, min_samples_leaf=3, class_weight=weight, random_state=25)

def fit(model, Xtr, ytr, res='ros', indicator=False, scaler=None):
    """Impute -> resample -> scale -> fit, all on training data only."""
    imp = KNNImputer(n_neighbors=5, weights='distance', add_indicator=indicator)
    A, b = imp.fit_transform(Xtr), ytr
    if res == 'ros': A, b = RandomOverSampler(random_state=25).fit_resample(A, b)
    if res == 'smote': A, b = SMOTE(random_state=25).fit_resample(A, b)
    sc = scaler or StandardScaler()
    A = sc.fit_transform(A); model.fit(A, b)
    predict = lambda Z: model.predict_proba(sc.transform(imp.transform(Z)))[:, 1]
    predict.train = (model.predict_proba(A)[:, 1], np.asarray(b))
    return predict

logit = lambda p: np.log(np.clip(p, 1e-6, 1-1e-6) / (1-np.clip(p, 1e-6, 1-1e-6)))
expit = lambda z: 1 / (1 + np.exp(-z))

def calib(yt, p):
    yt, z = np.asarray(yt), logit(p)
    nll = lambda a: np.sum(np.logaddexp(0, a+z) - yt*(a+z))
    citl = minimize_scalar(nll, bounds=(-10, 10), method='bounded').x
    joint = LR(C=np.inf, max_iter=2000).fit(z[:, None], yt)
    icpt, slope = joint.intercept_[0], joint.coef_[0, 0]
    bins = np.minimum((p*10).astype(int), 9)
    ece = sum(abs(yt[bins == i].mean() - p[bins == i].mean()) * (bins == i).mean() for i in np.unique(bins))
    return icpt, slope, ece, citl

def metrics(yt, p):
    i, s, e, c = calib(yt, p); yt = np.asarray(yt)
    return dict(auc=auc(yt, p), brier=brier(yt, p), intercept=i, citl=c, slope=s, mean_risk=p.mean(), ece=e,
                sens=(p[yt == 1] >= .5).mean(), spec=(p[yt == 0] < .5).mean())

def holm(p):
    p = np.asarray(p); order = np.argsort(p); out = np.empty(len(p))
    out[order] = np.minimum(1, np.maximum.accumulate((len(p)-np.arange(len(p))) * p[order]))
    return out

def save(name, rows):
    df = pd.DataFrame(rows); df.to_csv(name + '.csv', index=False)
    print(f'\n== {name}\n{df.round(3).to_string(index=False)}')

PART = sys.argv[2] if len(sys.argv) > 2 else 'all'
kept = iqr(data); Xf, yf = kept[X.columns], kept.Outcome
folds = list(StratifiedKFold(10, shuffle=True, random_state=25).split(Xf, yf))

if PART in ('all', 'main'):
    # ---- Table 2 and Figure 2: retained vs excluded
    kept = iqr(data); out = data.drop(kept.index)
    rows = []
    for c in X.columns:
        a, b = kept[c].dropna(), out[c].dropna()
        pooled = np.sqrt((a.var() + b.var()) / 2)
        rows.append(dict(var=c, retained=a.median(), excluded=b.median(), smd=(a.mean()-b.mean())/pooled,
                         p=mannwhitneyu(a, b).pvalue))
    for r, p in zip(rows, holm([r['p'] for r in rows])): r['p'] = p
    save('table2_retained_excluded', rows)
    n1, n0 = y.sum(), (1-y).sum(); k1, k0 = kept.Outcome.sum(), (1-kept.Outcome).sum()
    pp = (k1+k0)/(n1+n0); z = (k1/n1-k0/n0)/np.sqrt(pp*(1-pp)*(1/n1+1/n0))
    print(f'n={len(kept)}, complete cases={len(data.dropna())}, retained {k1/n1:.3f} vs {k0/n0:.3f}, z={z:.2f}, p={2*norm.sf(abs(z)):.4f}')
    funnel, d = [len(data)], data
    for c in X.columns:
        q1, q3 = d[c].quantile([.25, .75]); d = d[d[c].between(q1-1.5*(q3-q1), q3+1.5*(q3-q1))]; funnel.append(len(d))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].bar(['Start', *X.columns], funnel); ax[0].tick_params(axis='x', rotation=60)
    ax[1].bar(['No diabetes', 'Diabetes'], [k0/n0, k1/n1]); ax[1].set_ylabel('Share retained')
    fig.tight_layout(); fig.savefig('f2_funnel.png', dpi=300); plt.close(fig)

    # ---- Table 3 extras, Figure 3, Table 5
    Xf, yf = kept[X.columns], kept.Outcome
    Xtr, Xte, ytr, yte = train_test_split(Xf, yf, test_size=.2, stratify=yf, random_state=25)
    probs = {n: fit(m, Xtr, ytr)(Xte) for n, m in models().items()}
    rng = np.random.default_rng(25); yv = yte.to_numpy()
    def boots(n):
        out = []
        while len(out) < n:
            i = rng.integers(0, len(yv), len(yv))
            if 0 < yv[i].sum() < len(i): out.append(i)
        return out
    B = boots(2000)
    save('table3_extras', [dict(model=n, auc=auc(yv, p), lo=np.percentile([auc(yv[i], p[i]) for i in B], 2.5),
         hi=np.percentile([auc(yv[i], p[i]) for i in B], 97.5), brier=brier(yv, p), mean_risk=p.mean()) for n, p in probs.items()])
    folds = list(StratifiedKFold(10, shuffle=True, random_state=25).split(Xf, yf))
    cvm = models(); cvm['HGB'] = cal_hgb(3)
    cvm['HGB'] = CalibratedClassifierCV(HGB(max_iter=150, max_depth=4, learning_rate=.05, l2_regularization=1., random_state=42), method='sigmoid', cv=3)
    F = {n: np.array([auc(yf.iloc[te], fit(m, Xf.iloc[tr], yf.iloc[tr])(Xf.iloc[te])) for tr, te in folds]) for n, m in cvm.items()}
    chi, p = friedmanchisquare(*F.values()); print(f'\nFriedman chi2={chi:.2f}, p={p:.3f}')
    B = boots(3000); rows = []
    for n in ['RF', 'HGB', 'SGD', 'MLP']:
        d = F['LR'] - F[n]; tv = d.mean()/np.sqrt(d.var(ddof=1)*(1/10 + 1/9))
        bd = [auc(yv[i], probs['LR'][i]) - auc(yv[i], probs[n][i]) for i in B]
        rows.append(dict(vs=n, cv_delta=d.mean(), t=tv, p=2*tdist.sf(abs(tv), 9), holdout_delta=auc(yv, probs['LR'])-auc(yv, probs[n]),
                         lo=np.percentile(bd, 2.5), hi=np.percentile(bd, 97.5)))
    for r, h in zip(rows, holm([r['p'] for r in rows])): r['p_holm'] = h
    save('table5_comparisons', rows)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for n, p in probs.items():
        a, b, _ = roc_curve(yv, p); ax[0].plot(a, b, label=f'{n} {auc(yv, p):.2f}')
    ax[0].legend(); ax[1].boxplot(list(F.values()), showmeans=True); ax[1].set_xticklabels(list(F))
    fig.tight_layout(); fig.savefig('f3_roc_cv.png', dpi=300); plt.close(fig)

    # ---- 100 repeated splits
    a = [auc(yf.iloc[te], fit(LR(random_state=25), Xf.iloc[tr], yf.iloc[tr])(Xf.iloc[te]))
         for tr, te in StratifiedShuffleSplit(100, test_size=.2, random_state=11).split(Xf, yf)]
    print(f'\n100 splits: mean={np.mean(a):.3f} sd={np.std(a, ddof=1):.3f} range={np.percentile(a, [2.5, 97.5]).round(3)} '
          f'seed25 percentile={np.mean(np.array(a) < auc(yv, probs["LR"]))*100:.0f}')

    # ---- Table 8: pooled out-of-fold calibration
    rows = []; yv8 = yf.to_numpy()
    for m, mk in [('LR', lambda: audit_model('LR')), ('RF', lambda: RF(random_state=25)), ('HGB', lambda: cal_hgb(3))]:
        for res in ['none', 'ros']:
            p = np.zeros(len(yf))
            for tr, te in folds: p[te] = fit(mk(), Xf.iloc[tr], yf.iloc[tr], res)(Xf.iloc[te])
            r = metrics(yv8, p); rg = np.random.default_rng(25)
            bs = np.array([[p[i].mean(), *calib(yv8[i], p[i])[:2]] for i in (rg.integers(0, len(p), len(p)) for _ in range(500))])
            lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
            for k, n in enumerate(['mean_risk', 'intercept', 'slope']): r[n+'_lo'], r[n+'_hi'] = lo[k], hi[k]
            rows.append(dict(model=m, res=res, **r))
    save('table8_calibration', rows)

    # ---- Strict comparator
    strict = {n: m for n, m in models().items() if n != 'SGD'}
    strict['HGB'] = CalibratedClassifierCV(HGB(max_iter=150, max_depth=4, learning_rate=.05, l2_regularization=1., random_state=42), method='sigmoid', cv=5)
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=.2, stratify=y, random_state=42)
    rows = []
    for n, m in strict.items():
        a = [auc(y.iloc[te], fit(m, X.iloc[tr], y.iloc[tr], 'none', scaler=RobustScaler())(X.iloc[te]))
             for tr, te in RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42).split(X, y)]
        rows.append(dict(model=n, cv_auc=np.mean(a), sd=np.std(a, ddof=1), holdout_auc=auc(yb, fit(m, Xa, ya, 'none', scaler=RobustScaler())(Xb))))
    save('strict_comparator', rows)
    imp, sc = KNNImputer(n_neighbors=5, weights='distance'), RobustScaler()
    A = sc.fit_transform(imp.fit_transform(Xa)); B_ = sc.transform(imp.transform(Xb))
    xgb = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=.05, subsample=.8, colsample_bytree=.8, random_state=42).fit(A, ya)
    v = np.abs(shap.TreeExplainer(xgb)(B_).values).mean(0)
    save('strict_shap', sorted([dict(feature=c, mean_abs_shap=s) for c, s in zip(X.columns, v)], key=lambda r: -r['mean_abs_shap']))

if PART in ('all', 'factorial'):
    # ---- Tables 6, 7, 9, 10 and decision curves
    fact, rem, thr, dca = [], [], [], []
    ts = np.linspace(.1, .5, 9)
    for s, (tr, te) in enumerate(StratifiedShuffleSplit(25, test_size=.2, random_state=0).split(X, y)):
        Xte_, yte_ = X.iloc[te], y.iloc[te].to_numpy()
        for fname, f in FILTERS.items():
            t = f(data.iloc[tr]); A, b = t[X.columns], t.Outcome
            for m in ['LR', 'RF']:
                for res in ['none', 'ros', 'smote', 'weights']:
                    p = fit(audit_model(m, 'balanced' if res == 'weights' else None), A, b, res)(Xte_)
                    fact.append(dict(filter=fname, model=m, res=res, split=s, n_train=len(b), **metrics(yte_, p)))
                    if fname == 'none' and m == 'LR' and res in ('none', 'ros'):
                        dca.append((res, p, yte_))
                if fname == 'none':
                    p = fit(audit_model(m), A, b, 'none', indicator=True)(Xte_)
                    fact.append(dict(filter=fname, model=m, res='indicator', split=s, n_train=len(b), **metrics(yte_, p)))
                if fname not in ('none', 'iqr_complete'): continue
                full = fit(audit_model(m), A, b); p = full(Xte_); shifted = expit(logit(p) + logit(b.mean()))
                Af, Ac, bf, bc = train_test_split(A, b, test_size=.25, stratify=b, random_state=0)
                part = fit(audit_model(m), Af, bf); pc, pt = part(Ac), part(Xte_)
                platt = LR(C=np.inf).fit(logit(pc)[:, None], bc).predict_proba(logit(pt)[:, None])[:, 1]
                iso = IsotonicRegression(out_of_bounds='clip').fit(pc, bc).predict(pt)
                for corr, q in [('uncorrected', p), ('prior_shift', shifted), ('platt', platt), ('isotonic', iso)]:
                    rem.append(dict(filter=fname, model=m, correction=corr, **metrics(yte_, q)))
                    if fname == 'none' and m == 'LR' and corr == 'prior_shift': dca.append(('ros+shift', q, yte_))
                if fname == 'iqr_complete':
                    for res in ['none', 'ros']:
                        full = fit(audit_model(m), A, b, res); p = full(Xte_); oof = np.zeros(len(b))
                        for i, j in StratifiedKFold(5, shuffle=True, random_state=25).split(A, b):
                            oof[j] = fit(audit_model(m), A.iloc[i], b.iloc[i], res)(A.iloc[j])
                        def youden(t_, q):
                            fp, tp, th = roc_curve(t_, q); return th[np.argmax(tp-fp)]
                        for rule, c in [('default', .5), ('in_sample', youden(full.train[1], full.train[0])), ('out_of_fold', youden(b, oof))]:
                            thr.append(dict(model=m, res=res, rule=rule, threshold=c,
                                            sens=(p[yte_ == 1] >= c).mean(), spec=(p[yte_ == 0] < c).mean()))
    fact = pd.DataFrame(fact)
    g = fact.drop(columns='split').groupby(['filter', 'model', 'res'])
    save('table6_7_factorial', g.mean().join(g.auc.std().rename('auc_sd')).reset_index())
    save('table9_remedies', pd.DataFrame(rem).groupby(['filter', 'model', 'correction'], sort=False).mean().reset_index())
    save('table10_thresholds', pd.DataFrame(thr).groupby(['model', 'res', 'rule'], sort=False).mean().reset_index())
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    for k, col in enumerate(['auc', 'intercept', 'mean_risk']):
        fact[(fact.model == 'LR') & (fact.res != 'indicator')].groupby(['filter', 'res'])[col].mean().unstack().plot.bar(ax=ax[k], title=col)
    fig.tight_layout(); fig.savefig('f5_factorial.png', dpi=300); plt.close(fig)
    nb = {}
    for name, p, t_ in dca:
        nb.setdefault(name, []).append([((p >= c) & (t_ == 1)).mean() - ((p >= c) & (t_ == 0)).mean()*c/(1-c) for c in ts])
    save('decision_curves', [dict(arm=n, threshold=c, net_benefit=v) for n, a_ in nb.items() for c, v in zip(ts, np.mean(a_, axis=0))])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for name in ['none', 'ros']:
        p = np.concatenate([q for n, q, _ in dca if n == name]); t_ = np.concatenate([v for n, _, v in dca if n == name])
        bins = pd.qcut(p, 8, labels=False)
        ax[0].plot([p[bins == i].mean() for i in range(8)], [t_[bins == i].mean() for i in range(8)], 'o-', label=name)
    ax[0].plot([0, 1], [0, 1], 'k--'); ax[0].legend()
    for name, v in nb.items(): ax[1].plot(ts, np.mean(v, axis=0), label=name)
    ax[1].legend(); fig.tight_layout(); fig.savefig('f4_reliability_dca.png', dpi=300); plt.close(fig)

