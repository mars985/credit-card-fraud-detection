"""Re-evaluate the practicum's XGBoost setup on a realistic (imbalanced) holdout.

Report setup (Appendix A): undersample non-fraud to 5:1, split 80/20 then 75/25,
XGBoost eta=0.039, max_depth=2, subsample=0.8, colsample_bytree=0.9, early stop 50 on AUC.
Problem: the test set came from the balanced data, so 0.98 AUC says little about real traffic.

Here: stratified 60/20/20 split of the FULL data first (valid/test keep the 0.17% fraud rate),
then each training strategy only changes the TRAIN portion. Threshold is picked on the
imbalanced validation set (max F1) and applied unchanged to test. Repeated over 5 seeds.
"""
import sys
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             precision_recall_curve, precision_score, recall_score)
from sklearn.model_selection import train_test_split

CSV = sys.argv[1]
df = pd.read_csv(CSV)
predictors = [c for c in df.columns if c != "Class"]

PARAMS = dict(objective="binary:logistic", eta=0.039, max_depth=2, subsample=0.8,
              colsample_bytree=0.9)


def best_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    i = int(np.nanargmax(f1[:-1]))
    return thr[i]


def recall_at_precision(y, p, target):
    prec, rec, _ = precision_recall_curve(y, p)
    ok = prec >= target
    return rec[ok].max() if ok.any() else 0.0


def fit(train, valid, seed, extra=None, metric="aucpr"):
    params = dict(PARAMS, eval_metric=metric, seed=seed, **(extra or {}))
    dtr = xgb.DMatrix(train[predictors], train["Class"].values)
    dva = xgb.DMatrix(valid[predictors], valid["Class"].values)
    return xgb.train(params, dtr, 1000, [(dva, "valid")], early_stopping_rounds=50,
                     maximize=True, verbose_eval=False)


def predict(model, d):
    return model.predict(xgb.DMatrix(d[predictors]),
                         iteration_range=(0, model.best_iteration + 1))


rows = []
for seed in range(5):
    rng = np.random.RandomState(seed)

    # --- Original report method (balanced test) for reference ---
    fraud = df[df.Class == 1]
    bal = pd.concat([fraud, df[df.Class == 0].sample(len(fraud) * 5, random_state=seed)])
    btr, bte = train_test_split(bal, test_size=0.2, random_state=seed, shuffle=True)
    btr, bva = train_test_split(btr, test_size=0.25, random_state=seed, shuffle=True)
    m = fit(btr, bva, seed, metric="auc")
    rows.append(dict(seed=seed, method="report: balanced test",
                     roc_auc=roc_auc_score(bte.Class, predict(m, bte))))

    # --- Realistic split: valid/test keep natural fraud rate ---
    tr, te = train_test_split(df, test_size=0.2, stratify=df.Class, random_state=seed)
    tr, va = train_test_split(tr, test_size=0.25, stratify=tr.Class, random_state=seed)

    strategies = {}
    trf = tr[tr.Class == 1]
    strategies["undersample 5:1"] = (pd.concat([trf, tr[tr.Class == 0].sample(
        len(trf) * 5, random_state=seed)]), None)
    strategies["full data"] = (tr, None)
    spw = (tr.Class == 0).sum() / (tr.Class == 1).sum()
    strategies["full + scale_pos_weight"] = (tr, {"scale_pos_weight": spw})

    for name, (train, extra) in strategies.items():
        m = fit(train, va, seed, extra)
        pv, pt = predict(m, va), predict(m, te)
        t = best_threshold(va.Class, pv)
        yhat = (pt >= t).astype(int)
        rows.append(dict(seed=seed, method=name,
                         roc_auc=roc_auc_score(te.Class, pt),
                         pr_auc=average_precision_score(te.Class, pt),
                         precision=precision_score(te.Class, yhat, zero_division=0),
                         recall=recall_score(te.Class, yhat),
                         recall_at_p90=recall_at_precision(te.Class, pt, 0.90),
                         tp=int(((yhat == 1) & (te.Class == 1)).sum()),
                         fp=int(((yhat == 1) & (te.Class == 0)).sum()),
                         n_fraud=int(te.Class.sum()), n_test=len(te)))

    # --- Isolation Forest, report config, scored on same test set ---
    iso = IsolationForest(contamination=0.001, random_state=seed, n_jobs=-1)
    iso.fit(tr[predictors])
    s = -iso.score_samples(te[predictors])
    yhat = (iso.predict(te[predictors]) == -1).astype(int)
    rows.append(dict(seed=seed, method="isolation forest",
                     roc_auc=roc_auc_score(te.Class, s),
                     pr_auc=average_precision_score(te.Class, s),
                     precision=precision_score(te.Class, yhat, zero_division=0),
                     recall=recall_score(te.Class, yhat)))
    print(f"seed {seed} done", flush=True)

res = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(res.groupby("method").agg(["mean", "std"]).round(3).T.to_string())
print()
print(res.round(3).to_string())
