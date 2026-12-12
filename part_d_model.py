"""Part D: churn model, leakage check, model comparison, imbalance handling and a threshold chosen by rupees.

Run:  python part_d_model.py
Reads outputs/subscriber_features.csv (Part B) in file order. Every random choice uses 42.
"""
import json
import os
import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
NUMERIC = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay", "tickets_90d",
           "avg_resolution_hours", "high_priority_tickets", "usage_change_pct", "usage_3m_avg_gb"]
CATEGORICAL = ["line", "contract"]
LEAKS = ["retention_offer_declined", "cancellation_reason"]
THRESHOLDS = [round(0.10 + 0.05 * i, 2) for i in range(13)]          # 0.10, 0.15, ..., 0.70
CONTACT_COST_INR, RETAIN_RATE, RETAINED_VALUE_INR = 500, 0.35, 4800
CV = StratifiedKFold(5, shuffle=True, random_state=SEED)


def load():
    df = pd.read_csv("outputs/subscriber_features.csv", keep_default_na=False, na_values=[""])
    df[["tickets_90d", "high_priority_tickets"]] = df[["tickets_90d", "high_priority_tickets"]].fillna(0)
    df["cancellation_reason"] = df["cancellation_reason"].fillna("")
    return df


def encode(df):
    """Dummy-encode before the split: 9 numeric + line_mobile + contract_one-year + contract_two-year = 12 columns."""
    return pd.get_dummies(df[NUMERIC + CATEGORICAL], columns=CATEGORICAL, drop_first=True).astype(float)


def pipeline(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def logreg(**kw):
    return LogisticRegression(max_iter=1000, random_state=SEED, **kw)


def r4(x):
    return round(float(x), 4)


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


# ----------------------------------------------------------------------------- Task 2
def leakage_scan(df, y):
    cols = {c: df[c] for c in NUMERIC}
    cols["avg_resolution_hours"] = df["avg_resolution_hours"].fillna(df["avg_resolution_hours"].median())
    cols["retention_offer_declined"] = df["retention_offer_declined"]
    cols["cancellation_reason"] = (df["cancellation_reason"] != "").astype(int)    # "is not empty" indicator
    rows = []
    for name, values in cols.items():
        a = roc_auc_score(y, values)
        auc = max(a, 1 - a)
        rows.append((name, r4(auc), auc >= 0.90))
    return pd.DataFrame(rows, columns=["feature", "single_feature_auc", "flagged"])


def leakage_models(X, df, y, train_idx, test_idx):
    leaks = pd.DataFrame({"retention_offer_declined": df["retention_offer_declined"].astype(float),
                          "cancellation_reason": (df["cancellation_reason"] != "").astype(float)})
    rows = []
    for variant, data in [("clean", X), ("with_leaks", pd.concat([X, leaks], axis=1))]:
        model = pipeline(logreg()).fit(data.iloc[train_idx], y.iloc[train_idx])
        auc = roc_auc_score(y.iloc[test_idx], model.predict_proba(data.iloc[test_idx])[:, 1])
        coefs = np.sort(np.abs(model[-1].coef_[0]))
        rows.append((variant, r4(auc), r4(coefs[-1]), r4(np.median(coefs[:-1]))))
    return pd.DataFrame(rows, columns=["variant", "test_auc", "largest_abs_coefficient",
                                       "median_abs_other_coefficients"])


# ----------------------------------------------------------------------------- Task 3
def candidate_models():
    models = {"lr": logreg()}
    for k in (3, 5, 7, 9, 11):
        models["knn_k%d" % k] = KNeighborsClassifier(n_neighbors=k)
    models["knn_k7_manhattan"] = KNeighborsClassifier(n_neighbors=7, p=1)
    models["dt_entropy"] = DecisionTreeClassifier(criterion="entropy", random_state=SEED)
    models["dt_gini"] = DecisionTreeClassifier(criterion="gini", random_state=SEED)
    models["dt_entropy_d4"] = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED)
    for n in (10, 20, 50, 100):
        models["rf_%d" % n] = RandomForestClassifier(n_estimators=n, random_state=SEED)
    for lr in (0.1, 0.5):
        models["gb_lr%s" % lr] = GradientBoostingClassifier(learning_rate=lr, max_depth=3, n_estimators=100,
                                                             random_state=SEED)
    return models


def compare_models(X_train, y_train):
    rows = []
    for name, model in candidate_models().items():
        res = cross_validate(pipeline(model), X_train, y_train, cv=CV, scoring=["f1", "roc_auc", "accuracy"],
                             return_train_score=True)
        auc_mean, auc_std = res["test_roc_auc"].mean(), res["test_roc_auc"].std(ddof=1)
        rows.append((name, r4(res["test_f1"].mean()), r4(res["test_f1"].std(ddof=1)), r4(auc_mean), r4(auc_std),
                     r4(auc_mean - 2 * auc_std), r4(auc_mean + 2 * auc_std), r4(res["test_accuracy"].mean()),
                     r4(res["train_accuracy"].mean()), r4(res["fit_time"].mean())))
        print("  cv", name, flush=True)
    return pd.DataFrame(rows, columns=["model", "cv_f1_mean", "cv_f1_std", "cv_auc_mean", "cv_auc_std",
                                       "cv_auc_low", "cv_auc_high", "cv_accuracy_mean", "train_accuracy_mean",
                                       "fit_seconds_mean"])


# ----------------------------------------------------------------------------- Task 4
def scores(y_true, prob, cut=0.5):
    pred = (prob >= cut).astype(int)
    return (r4(accuracy_score(y_true, pred)), r4(precision_score(y_true, pred, zero_division=0)),
            r4(recall_score(y_true, pred)), r4(f1_score(y_true, pred)), r4(roc_auc_score(y_true, prob)))


def imbalance(X_train, y_train, X_test, y_test):
    prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(X_train)   # training rows only
    Xtr, Xte = prep.transform(X_train), prep.transform(X_test)
    X_sm, y_sm = SMOTE(random_state=SEED).fit_resample(Xtr, y_train)                       # never the test rows
    rows = []
    for name, model, (Xf, yf) in [("none", logreg(), (Xtr, y_train)),
                                  ("class_weight_balanced", logreg(class_weight="balanced"), (Xtr, y_train)),
                                  ("smote", logreg(), (X_sm, y_sm))]:
        model.fit(Xf, yf)
        rows.append((name,) + scores(y_test, model.predict_proba(Xte)[:, 1]))
    table = pd.DataFrame(rows, columns=["strategy", "accuracy", "precision", "recall", "f1", "roc_auc"])
    return table, len(y_sm), int(y_sm.sum())


# ----------------------------------------------------------------------------- Task 5
def net_value(tp, fp, contact_cost=CONTACT_COST_INR):
    return round(tp * RETAIN_RATE * RETAINED_VALUE_INR - (tp + fp) * contact_cost)


def threshold_table(y_test, prob):
    rows = []
    y = y_test.to_numpy()
    for t in THRESHOLDS:
        contact = prob >= t
        tp = int((contact & (y == 1)).sum())
        fp = int((contact & (y == 0)).sum())
        fn = int((~contact & (y == 1)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append((t, tp, fp, fn, r4(precision), r4(recall), r4(f1), net_value(tp, fp)))
    return pd.DataFrame(rows, columns=["threshold", "tp", "fp", "fn", "precision", "recall", "f1", "net_value_inr"])


def first_max(table, col):
    """Row with the largest value; on a tie the lower threshold wins (the table is sorted by threshold)."""
    return table.loc[table[col].idxmax()]


# ----------------------------------------------------------------------------- Task 6
def band(p, t):
    return "High" if p >= t else "Medium" if p >= t / 2 else "Low"


def main():
    os.makedirs("outputs", exist_ok=True)
    df = load()
    X, y = encode(df), df["churned"].astype(int)
    idx = np.arange(len(df))
    train_idx, test_idx = train_test_split(idx, test_size=0.2, random_state=SEED, stratify=y)
    X_train, X_test, y_train, y_test = X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]

    # Task 1: split and the lazy "nobody churns" baseline
    split = {"train_rows": len(train_idx), "test_rows": len(test_idx), "train_churners": int(y_train.sum()),
             "test_churners": int(y_test.sum()), "lazy_accuracy": r4((y_test == 0).mean()), "lazy_recall": 0.0}

    # Task 2: leakage
    leakage_scan(df, y).to_csv("outputs/leakage_scan.csv", index=False)
    leakage_models(X, df, y, train_idx, test_idx).to_csv("outputs/leakage_model_comparison.csv", index=False)

    # Task 3: sixteen models, 5-fold CV on the training rows
    compare_models(X_train, y_train).to_csv("outputs/model_comparison.csv", index=False)

    # Task 4: imbalance three ways
    imb, sm_rows, sm_churners = imbalance(X_train, y_train, X_test, y_test)
    imb.to_csv("outputs/imbalance_comparison.csv", index=False)
    split.update({"smote_train_rows": sm_rows, "smote_train_churners": sm_churners})
    write_json("outputs/split_and_baseline.json", split)

    # Task 5: threshold by money, with the plain logistic regression
    lr = pipeline(logreg()).fit(X_train, y_train)
    prob_test = lr.predict_proba(X_test)[:, 1]
    table = threshold_table(y_test, prob_test)
    table.to_csv("outputs/threshold_table.csv", index=False)
    best, best_f1 = first_max(table, "net_value_inr"), first_max(table, "f1")
    chosen = {"threshold": float(best["threshold"]), "net_value_inr": int(best["net_value_inr"]),
              "f1_optimal_threshold": float(best_f1["threshold"]),
              "net_value_at_f1_optimal_inr": int(best_f1["net_value_inr"])}
    write_json("outputs/chosen_threshold.json", chosen)

    # sensitivity for README D-4: the same 13 thresholds with the contact cost doubled to INR 1,000
    doubled = table[["threshold", "tp", "fp"]].copy()
    doubled["net_value_inr_contact_1000"] = [net_value(tp, fp, 2 * CONTACT_COST_INR)
                                             for tp, fp in zip(doubled["tp"], doubled["fp"])]
    doubled.to_csv("outputs/threshold_contact_cost_doubled.csv", index=False)

    # Task 6: coefficients and out-of-fold scores for everyone
    pd.DataFrame({"feature": X.columns, "coefficient": np.round(lr[-1].coef_[0], 4)}).to_csv(
        "outputs/lr_coefficients.csv", index=False)
    oof = cross_val_predict(pipeline(logreg()), X, y, cv=CV, method="predict_proba")[:, 1]
    T = chosen["threshold"]
    scored = pd.DataFrame({"subscriber_id": df["subscriber_id"], "churn_probability": np.round(oof, 4)})
    scored["risk_band"] = [band(p, T) for p in scored["churn_probability"]]
    scored.to_csv("outputs/churn_scores.csv", index=False)
    bands = ["High", "Medium", "Low"]
    summary = {"oof_roc_auc": r4(roc_auc_score(y, oof)), "threshold": T,
               "rows_per_band": {b: int((scored["risk_band"] == b).sum()) for b in bands},
               "churn_rate_per_band": {b: r4(y[scored["risk_band"] == b].mean()) for b in bands}}
    write_json("outputs/churn_scores_summary.json", summary)

    for name in ["leakage_scan", "leakage_model_comparison", "model_comparison", "imbalance_comparison",
                 "threshold_table", "threshold_contact_cost_doubled", "lr_coefficients"]:
        print("==", name)
        print(pd.read_csv("outputs/%s.csv" % name).to_string(index=False))
    for name in ["split_and_baseline", "chosen_threshold", "churn_scores_summary"]:
        print("==", name, open("outputs/%s.json" % name).read())


if __name__ == "__main__":
    t0 = time.time()
    main()
    print("done in %.1f s" % (time.time() - t0))
