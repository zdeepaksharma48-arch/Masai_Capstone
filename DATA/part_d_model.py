import json
import os
import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb",
]
CANDIDATES = NUMERIC_FEATURES + ["line", "contract"]
LEAK_FEATURES = ["retention_offer_declined", "cancellation_reason"]
TARGET = "churned"
SEED = 42


def load_features():
    df = pd.read_csv(
        "outputs/subscriber_features.csv", keep_default_na=False
    )
    for column in ("tickets_90d", "high_priority_tickets"):
        df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0)
    df["autopay"] = df["autopay"].map({"Yes": 1, "No": 0}).astype(float)
    for column in NUMERIC_FEATURES:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df[TARGET] = pd.to_numeric(df[TARGET]).astype(int)
    return df


def encode_clean_features(df):
    x = pd.get_dummies(
        df[CANDIDATES],
        columns=["line", "contract"],
        drop_first=True,
    ).astype(float)
    return x


def make_lr(class_weight=None):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            random_state=SEED,
            class_weight=class_weight,
        ),
    )


def make_cv():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def write_split_baseline(y, y_train, y_test):
    train_rows = len(y_train)
    test_rows = len(y_test)
    test_churners = int(y_test.sum())
    baseline = {
        "train_rows": train_rows,
        "test_rows": test_rows,
        "train_churners": int(y_train.sum()),
        "test_churners": test_churners,
        "lazy_accuracy": float((y_test == 0).mean()),
        "lazy_recall": 0.0,
    }
    return baseline


def write_leakage_outputs(df, y, x_train, x_test, y_train, y_test):
    scan_rows = []
    for feature in NUMERIC_FEATURES:
        values = df[feature].copy()
        if values.isna().any():
            values = values.fillna(values.median())
        auc = roc_auc_score(y, values)
        direction_free = max(auc, 1 - auc)
        scan_rows.append((
            feature,
            direction_free,
            direction_free >= 0.90,
        ))

    leak_columns = {
        "retention_offer_declined": pd.to_numeric(
            df["retention_offer_declined"], errors="coerce"
        ),
        "cancellation_reason": df["cancellation_reason"].astype(str).str.strip().ne("").astype(int),
    }
    for feature, values in leak_columns.items():
        if values.isna().any():
            values = values.fillna(values.median())
        auc = roc_auc_score(y, values)
        direction_free = max(auc, 1 - auc)
        scan_rows.append((
            feature,
            direction_free,
            direction_free >= 0.90,
        ))
    pd.DataFrame(
        scan_rows,
        columns=["feature", "single_feature_auc", "flagged"],
    ).to_csv("outputs/leakage_scan.csv", index=False)

    with_leaks = x_train.copy()
    with_leaks["retention_offer_declined"] = leak_columns[
        "retention_offer_declined"
    ].loc[x_train.index]
    with_leaks["cancellation_reason"] = leak_columns[
        "cancellation_reason"
    ].loc[x_train.index]
    test_with_leaks = x_test.copy()
    test_with_leaks["retention_offer_declined"] = leak_columns[
        "retention_offer_declined"
    ].loc[x_test.index]
    test_with_leaks["cancellation_reason"] = leak_columns[
        "cancellation_reason"
    ].loc[x_test.index]

    comparison = []
    for variant, train_x, test_x in (
        ("clean", x_train, x_test),
        ("with_leaks", with_leaks, test_with_leaks),
    ):
        model = make_lr()
        model.fit(train_x, y_train)
        probs = model.predict_proba(test_x)[:, 1]
        coefficients = model.named_steps["logisticregression"].coef_[0]
        absolute_coefficients = np.abs(coefficients)
        largest_idx = int(np.argmax(absolute_coefficients))
        other_coefficients = np.delete(absolute_coefficients, largest_idx)
        comparison.append((
            variant,
            roc_auc_score(y_test, probs),
            absolute_coefficients[largest_idx],
            np.median(other_coefficients),
        ))
    pd.DataFrame(
        comparison,
        columns=[
            "variant",
            "test_auc",
            "largest_abs_coefficient",
            "median_abs_other_coefficients",
        ],
    ).to_csv("outputs/leakage_model_comparison.csv", index=False)


def model_definitions():
    models = [
        ("lr", LogisticRegression(max_iter=1000, random_state=SEED)),
    ]
    for k in (3, 5, 7, 9, 11):
        models.append((f"knn_k{k}", KNeighborsClassifier(n_neighbors=k)))
    models.append((
        "knn_k7_manhattan",
        KNeighborsClassifier(n_neighbors=7, p=1),
    ))
    models.extend([
        ("dt_entropy", DecisionTreeClassifier(
            criterion="entropy", random_state=SEED
        )),
        ("dt_gini", DecisionTreeClassifier(
            criterion="gini", random_state=SEED
        )),
        ("dt_entropy_d4", DecisionTreeClassifier(
            criterion="entropy", max_depth=4, random_state=SEED
        )),
    ])
    for n_estimators in (10, 20, 50, 100):
        models.append((
            f"rf_{n_estimators}",
            RandomForestClassifier(
                n_estimators=n_estimators, random_state=SEED
            ),
        ))
    for learning_rate in (0.1, 0.5):
        models.append((
            f"gb_lr{learning_rate}",
            GradientBoostingClassifier(
                learning_rate=learning_rate,
                max_depth=3,
                n_estimators=100,
                random_state=SEED,
            ),
        ))
    return models


def write_model_comparison(x_train, y_train):
    cv = make_cv()
    rows = []
    for name, estimator in model_definitions():
        pipeline = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            estimator,
        )
        result = cross_validate(
            pipeline,
            x_train,
            y_train,
            cv=cv,
            scoring=["f1", "roc_auc", "accuracy"],
            return_train_score=True,
        )
        auc_mean = result["test_roc_auc"].mean()
        auc_std = result["test_roc_auc"].std(ddof=1)
        rows.append((
            name,
            result["test_f1"].mean(),
            result["test_f1"].std(ddof=1),
            auc_mean,
            auc_std,
            auc_mean - 2 * auc_std,
            auc_mean + 2 * auc_std,
            result["test_accuracy"].mean(),
            result["train_accuracy"].mean(),
            result["fit_time"].mean(),
        ))
    pd.DataFrame(
        rows,
        columns=[
            "model",
            "cv_f1_mean",
            "cv_f1_std",
            "cv_auc_mean",
            "cv_auc_std",
            "cv_auc_low",
            "cv_auc_high",
            "cv_accuracy_mean",
            "train_accuracy_mean",
            "fit_seconds_mean",
        ],
    ).to_csv("outputs/model_comparison.csv", index=False)


def write_imbalance_comparison(x_train, x_test, y_train, y_test, baseline):
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(imputer.fit_transform(x_train))
    test_scaled = scaler.transform(imputer.transform(x_test))

    strategies = [
        ("none", LogisticRegression(max_iter=1000, random_state=SEED), train_scaled, y_train),
        (
            "class_weight_balanced",
            LogisticRegression(
                max_iter=1000,
                random_state=SEED,
                class_weight="balanced",
            ),
            train_scaled,
            y_train,
        ),
    ]
    smote = SMOTE(random_state=SEED)
    smote_x, smote_y = smote.fit_resample(train_scaled, y_train)
    baseline["smote_train_rows"] = len(smote_y)
    baseline["smote_train_churners"] = int(np.sum(smote_y))
    strategies.append((
        "smote",
        LogisticRegression(max_iter=1000, random_state=SEED),
        smote_x,
        smote_y,
    ))

    rows = []
    for name, model, fit_x, fit_y in strategies:
        model.fit(fit_x, fit_y)
        predicted = model.predict(test_scaled)
        probs = model.predict_proba(test_scaled)[:, 1]
        rows.append((
            name,
            accuracy_score(y_test, predicted),
            precision_score(y_test, predicted, zero_division=0),
            recall_score(y_test, predicted, zero_division=0),
            f1_score(y_test, predicted, zero_division=0),
            roc_auc_score(y_test, probs),
        ))
    pd.DataFrame(
        rows,
        columns=["strategy", "accuracy", "precision", "recall", "f1", "roc_auc"],
    ).to_csv("outputs/imbalance_comparison.csv", index=False)


def write_threshold_outputs(model, x_test, y_test):
    probabilities = model.predict_proba(x_test)[:, 1]
    thresholds = np.round(np.arange(0.10, 0.701, 0.05), 2)
    rows = []
    for threshold in thresholds:
        predicted = probabilities >= threshold
        tp = int(((predicted == 1) & (y_test.to_numpy() == 1)).sum())
        fp = int(((predicted == 1) & (y_test.to_numpy() == 0)).sum())
        fn = int(((predicted == 0) & (y_test.to_numpy() == 1)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )
        net_value = tp * 0.35 * 4800 - (tp + fp) * 500
        rows.append((
            threshold, tp, fp, fn, precision, recall, f1, net_value,
        ))
    table = pd.DataFrame(
        rows,
        columns=[
            "threshold", "tp", "fp", "fn", "precision", "recall", "f1",
            "net_value_inr",
        ],
    )
    table.to_csv("outputs/threshold_table.csv", index=False)
    net_best = table["net_value_inr"].idxmax()
    f1_best = table["f1"].idxmax()
    chosen = {
        "threshold": float(table.loc[net_best, "threshold"]),
        "net_value_inr": float(table.loc[net_best, "net_value_inr"]),
        "f1_optimal_threshold": float(table.loc[f1_best, "threshold"]),
        "net_value_at_f1_optimal_inr": float(
            table.loc[f1_best, "net_value_inr"]
        ),
    }
    with open("outputs/chosen_threshold.json", "w", encoding="utf-8") as f:
        json.dump(chosen, f, indent=2)
    return chosen


def write_coefficients(model, x):
    coefficients = model.named_steps["logisticregression"].coef_[0]
    pd.DataFrame(
        {"feature": x.columns, "coefficient": coefficients}
    ).to_csv("outputs/lr_coefficients.csv", index=False)


def write_oof_scores(x, y, subscriber_ids, threshold):
    pipeline = make_lr()
    cv = make_cv()
    probabilities = cross_val_predict(
        pipeline,
        x,
        y,
        cv=cv,
        method="predict_proba",
    )[:, 1]
    bands = np.where(
        probabilities >= threshold,
        "High",
        np.where(probabilities >= threshold / 2, "Medium", "Low"),
    )
    scores = pd.DataFrame({
        "subscriber_id": subscriber_ids,
        "churn_probability": np.round(probabilities, 4),
        "risk_band": bands,
    })
    scores.to_csv("outputs/churn_scores.csv", index=False)

    rows_per_band = {}
    churn_rate_per_band = {}
    for band in ("High", "Medium", "Low"):
        selected = bands == band
        rows_per_band[band] = int(selected.sum())
        churn_rate_per_band[band] = float(y.to_numpy()[selected].mean()) if selected.any() else 0.0
    summary = {
        "oof_roc_auc": float(roc_auc_score(y, probabilities)),
        "threshold": float(threshold),
        "rows_per_band": rows_per_band,
        "churn_rate_per_band": churn_rate_per_band,
    }
    with open("outputs/churn_scores_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def main():
    os.makedirs("outputs", exist_ok=True)
    df = load_features()
    y = df[TARGET]
    x = encode_clean_features(df)
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=SEED,
        stratify=y,
    )

    baseline = write_split_baseline(y, y_train, y_test)
    write_leakage_outputs(df, y, x_train, x_test, y_train, y_test)
    write_model_comparison(x_train, y_train)
    write_imbalance_comparison(x_train, x_test, y_train, y_test, baseline)
    with open("outputs/split_and_baseline.json", "w", encoding="utf-8") as f:
        json.dump(baseline, f, indent=2)

    logistic = make_lr()
    logistic.fit(x_train, y_train)
    chosen = write_threshold_outputs(logistic, x_test, y_test)
    write_coefficients(logistic, x)
    write_oof_scores(x, y, df["subscriber_id"], chosen["threshold"])


if __name__ == "__main__":
    main()
