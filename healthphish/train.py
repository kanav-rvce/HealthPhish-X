"""Training + evaluation pipeline: EDA, model comparison, generalisation test, ablation, final model.

Run:  python -m healthphish.train            (builds dataset if missing)
      python -m healthphish.train --public-csv path/to/public.csv --url-col url --label-col status
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .dataset import build_dataset
from .features import FEATURE_GROUPS, FEATURE_NAMES, extract_matrix

warnings.filterwarnings("ignore")
SEED = 42
ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
sns.set_theme(style="whitegrid", context="notebook")


# ------------------------------------------------------------------------------------------
def get_models() -> dict[str, tuple]:
    return {
        "Logistic Regression": (
            Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=3000, random_state=SEED))]),
            {"clf__C": [0.1, 1, 10]}),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=SEED),
            {"max_depth": [5, 10, None], "min_samples_leaf": [1, 5]}),
        "KNN": (
            Pipeline([("sc", StandardScaler()), ("clf", KNeighborsClassifier())]),
            {"clf__n_neighbors": [3, 5, 11], "clf__weights": ["uniform", "distance"]}),
        "Random Forest": (
            RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
            {"max_depth": [10, None], "min_samples_leaf": [1, 3]}),
    }


def metrics(y, pred, proba) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0),
            "roc_auc": roc_auc_score(y, proba) if len(set(y)) > 1 else float("nan"),
            "fpr": fp / max(fp + tn, 1), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def load_features(df: pd.DataFrame, cache: Path) -> pd.DataFrame:
    if cache.exists():
        c = pd.read_csv(cache)
        if "__url" in c and c["__url"].tolist() == df["url"].tolist() and list(c.columns[:-1]) == FEATURE_NAMES:
            return c.drop(columns="__url")
    X = extract_matrix(df["url"])
    X.assign(__url=df["url"].values).to_csv(cache, index=False)
    return X


# ------------------------------------------------------------------------------------------
# EDA
# ------------------------------------------------------------------------------------------
def run_eda(df: pd.DataFrame, X: pd.DataFrame):
    FIG.mkdir(parents=True, exist_ok=True)
    y = df["label"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    df["label"].map({0: "Legitimate", 1: "Phishing"}).value_counts().plot.bar(ax=ax[0], color=["#4C72B0", "#C44E52"])
    ax[0].set_title("Class balance"); ax[0].set_ylabel("URLs"); ax[0].tick_params(axis="x", rotation=0)
    df["technique"].value_counts().sort_values().plot.barh(ax=ax[1], color="#55A868")
    ax[1].set_title("URLs per source/technique")
    plt.tight_layout(); plt.savefig(FIG / "01_class_balance.png", dpi=150); plt.close()

    key = ["url_length", "num_subdomains", "host_entropy", "brand_sim", "brand_min_edit", "hc_kw_host",
           "urgency_kw", "sensitive_kw"]
    fig, axes = plt.subplots(2, 4, figsize=(17, 7))
    tmp = X.assign(Class=y.map({0: "Legitimate", 1: "Phishing"}))
    for a, c in zip(axes.ravel(), key):
        sns.boxplot(data=tmp, x="Class", y=c, ax=a, palette=["#4C72B0", "#C44E52"], showfliers=False)
        a.set_title(c); a.set_xlabel("")
    plt.tight_layout(); plt.savefig(FIG / "02_feature_distributions.png", dpi=150); plt.close()

    bin_cols = ["has_https", "suspicious_tld", "has_ip_host", "has_at_symbol", "is_official_domain",
                "brand_token_in_host_unofficial", "official_domain_in_subdomain_or_path", "brand_homoglyph"]
    rates = X[bin_cols].groupby(y.map({0: "Legitimate", 1: "Phishing"})).mean().T
    rates.plot.bar(figsize=(10, 4.5), color=["#4C72B0", "#C44E52"]); plt.ylabel("Share of URLs with flag")
    plt.title("Binary indicator prevalence by class"); plt.xticks(rotation=35, ha="right")
    plt.tight_layout(); plt.savefig(FIG / "03_binary_indicators.png", dpi=150); plt.close()

    corr = X.assign(label=y).corr(numeric_only=True)
    plt.figure(figsize=(14, 11))
    sns.heatmap(corr, cmap="coolwarm", center=0, square=True, cbar_kws={"shrink": 0.6}, xticklabels=True, yticklabels=True)
    plt.xticks(fontsize=6); plt.yticks(fontsize=6); plt.title("Feature correlation (incl. label)")
    plt.tight_layout(); plt.savefig(FIG / "04_correlation_heatmap.png", dpi=150); plt.close()
    return corr["label"].drop("label").sort_values(key=np.abs, ascending=False)


# ------------------------------------------------------------------------------------------
# Generalisation: leave-one-technique-out (LOTO)
# ------------------------------------------------------------------------------------------
def loto_eval(estimator, X: pd.DataFrame, df: pd.DataFrame, cols: list[str], legit_hold: np.ndarray) -> pd.DataFrame:
    """Train without one phishing technique, test on that unseen technique + held-out legitimate URLs."""
    rows = []
    y = df["label"].values
    techniques = sorted(df.loc[df.label == 1, "technique"].unique())
    for t in techniques:
        test_mask = (df["technique"] == t).values | legit_hold
        train_mask = ~test_mask
        # drop the held-out technique AND keep other legit rows for training
        m = clone(estimator).fit(X.loc[train_mask, cols], y[train_mask])
        pred = m.predict(X.loc[test_mask, cols])
        proba = m.predict_proba(X.loc[test_mask, cols])[:, 1]
        r = metrics(y[test_mask], pred, proba)
        rows.append({"technique": t, "recall_unseen": r["recall"], "fpr": r["fpr"], "f1": r["f1"]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------
def main(public_csv: str | None = None, url_col: str = "url", label_col: str = "label", quick: bool = False):
    t0 = time.time()
    (ROOT / "data").mkdir(exist_ok=True); (ROOT / "models").mkdir(exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    data_path = ROOT / "data" / "healthphish_dataset.csv"
    if public_csv or not data_path.exists():
        kw = {"url_col": url_col, "label_col": label_col} if public_csv else {}
        build_dataset(public_csv, **kw).to_csv(data_path, index=False)
    df = pd.read_csv(data_path)
    X = load_features(df, ROOT / "data" / "features.csv")
    y = df["label"].values
    print(f"Dataset: {len(df)} URLs | phishing share {y.mean():.2%} | {X.shape[1]} features")

    top_corr = run_eda(df, X)

    # ---- split ----
    idx = np.arange(len(df))
    tr, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=SEED)
    Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y[tr], y[te]

    # ---- tune + evaluate ----
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    results, tuned, probas = [], {}, {}
    for name, (est, grid) in get_models().items():
        s = time.time()
        gs = GridSearchCV(est, grid, scoring="f1", cv=cv, n_jobs=-1).fit(Xtr, ytr)
        fit_t = time.time() - s
        best = gs.best_estimator_
        s = time.time(); pred = best.predict(Xte); pred_t = (time.time() - s) / len(Xte) * 1000
        proba = best.predict_proba(Xte)[:, 1]
        m = metrics(yte, pred, proba)
        results.append({"model": name, "cv_f1_mean": gs.best_score_,
                        "cv_f1_std": gs.cv_results_["std_test_score"][gs.best_index_], **m,
                        "best_params": json.dumps({k: (None if v is None else v) for k, v in gs.best_params_.items()}),
                        "train_sec": fit_t, "ms_per_url": pred_t})
        tuned[name], probas[name] = best, proba
        print(f"{name:20s} CV-F1 {gs.best_score_:.4f} | test acc {m['accuracy']:.4f} P {m['precision']:.4f} "
              f"R {m['recall']:.4f} F1 {m['f1']:.4f} AUC {m['roc_auc']:.4f}")
    res = pd.DataFrame(results)
    res.to_csv(ROOT / "reports" / "model_comparison.csv", index=False)

    # figures: confusion matrices, ROC, comparison bars
    fig, axes = plt.subplots(1, 4, figsize=(17, 4))
    for a, (name, mdl) in zip(axes, tuned.items()):
        cm = confusion_matrix(yte, mdl.predict(Xte))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=a,
                    xticklabels=["Legit", "Phish"], yticklabels=["Legit", "Phish"])
        a.set_title(name); a.set_xlabel("Predicted"); a.set_ylabel("Actual")
    plt.tight_layout(); plt.savefig(FIG / "05_confusion_matrices.png", dpi=150); plt.close()

    plt.figure(figsize=(6.5, 5.5))
    for name, p in probas.items():
        fpr, tpr, _ = roc_curve(yte, p); plt.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(yte, p):.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=0.8); plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("ROC curves (held-out test set)"); plt.legend(loc="lower right")
    plt.tight_layout(); plt.savefig(FIG / "06_roc_curves.png", dpi=150); plt.close()

    res.set_index("model")[["accuracy", "precision", "recall", "f1"]].plot.bar(figsize=(9, 4.5), ylim=(0.8, 1.005))
    plt.xticks(rotation=0); plt.title("Model comparison (held-out test set)")
    plt.tight_layout(); plt.savefig(FIG / "07_model_comparison.png", dpi=150); plt.close()

    # ---- generalisation to unseen attack techniques (LOTO) ----
    rng = np.random.RandomState(SEED)
    legit_idx = np.where(y == 0)[0]
    hold = np.zeros(len(df), bool); hold[rng.choice(legit_idx, size=int(0.2 * len(legit_idx)), replace=False)] = True
    loto_rows = []
    for name, mdl in tuned.items():
        r = loto_eval(mdl, X, df, FEATURE_NAMES, hold); r.insert(0, "model", name); loto_rows.append(r)
    loto = pd.concat(loto_rows); loto.to_csv(ROOT / "reports" / "loto_generalisation.csv", index=False)
    piv = loto.pivot(index="technique", columns="model", values="recall_unseen")
    plt.figure(figsize=(8.5, 5)); sns.heatmap(piv, annot=True, fmt=".2f", cmap="RdYlGn", vmin=0, vmax=1)
    plt.title("Recall on an UNSEEN attack technique (leave-one-technique-out)")
    plt.tight_layout(); plt.savefig(FIG / "08_loto_recall.png", dpi=150); plt.close()
    loto_summary = loto.groupby("model")[["recall_unseen", "fpr", "f1"]].mean()
    print("\nLOTO (mean over unseen techniques):\n", loto_summary.round(3))

    # ---- ablation: do healthcare-specific features help? ----
    combos = {
        "General only": ["General URL/domain"],
        "General + Healthcare keywords": ["General URL/domain", "Healthcare keywords"],
        "General + Brand similarity": ["General URL/domain", "Brand similarity"],
        "All (General + Healthcare + Brand)": list(FEATURE_GROUPS),
    }
    abl = []
    for cname, groups in combos.items():
        cols = [c for g in groups for c in FEATURE_GROUPS[g]]
        for name, mdl in tuned.items():
            m_ = clone(mdl).fit(Xtr[cols], ytr)
            r = metrics(yte, m_.predict(Xte[cols]), m_.predict_proba(Xte[cols])[:, 1])
            lo = loto_eval(mdl, X, df, cols, hold)
            abl.append({"features": cname, "model": name, "n_features": len(cols), "test_f1": r["f1"],
                        "test_recall": r["recall"], "loto_mean_recall": lo.recall_unseen.mean(),
                        "loto_min_recall": lo.recall_unseen.min(), "loto_mean_f1": lo.f1.mean()})
    abl = pd.DataFrame(abl); abl.to_csv(ROOT / "reports" / "ablation_feature_groups.csv", index=False)
    plt.figure(figsize=(9.5, 4.8))
    sns.barplot(data=abl, x="features", y="loto_mean_recall", hue="model")
    plt.xticks(rotation=15, ha="right"); plt.ylabel("Mean recall on unseen techniques"); plt.xlabel("")
    plt.title("Ablation: value of healthcare-specific feature groups")
    plt.legend(bbox_to_anchor=(1.01, 1), loc="upper left", frameon=False)
    plt.tight_layout(); plt.savefig(FIG / "09_ablation.png", dpi=150); plt.close()
    print("\nAblation (LOTO mean recall):\n", abl.pivot(index="features", columns="model", values="loto_mean_recall").round(3))

    # ---- final model: best CV-F1, then calibrate probabilities for a meaningful risk score ----
    best_name = res.sort_values(["cv_f1_mean", "f1"], ascending=False).iloc[0]["model"]
    base = tuned[best_name]
    final = CalibratedClassifierCV(clone(base), method="sigmoid", cv=5).fit(Xtr, ytr)
    p_raw, p_cal = base.predict_proba(Xte)[:, 1], final.predict_proba(Xte)[:, 1]
    fm = metrics(yte, (p_cal >= 0.5).astype(int), p_cal)
    brier = {"raw": brier_score_loss(yte, p_raw), "calibrated": brier_score_loss(yte, p_cal)}
    fr, mp = calibration_curve(yte, p_cal, n_bins=10)
    fr0, mp0 = calibration_curve(yte, p_raw, n_bins=10)
    plt.figure(figsize=(5.5, 5)); plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.plot(mp0, fr0, "o-", label=f"Raw (Brier {brier['raw']:.4f})"); plt.plot(mp, fr, "s-", label=f"Calibrated (Brier {brier['calibrated']:.4f})")
    plt.xlabel("Predicted risk"); plt.ylabel("Observed phishing fraction"); plt.title(f"Calibration - {best_name}"); plt.legend()
    plt.tight_layout(); plt.savefig(FIG / "10_calibration.png", dpi=150); plt.close()

    pi = permutation_importance(final, Xte, yte, scoring="f1", n_repeats=5, random_state=SEED, n_jobs=-1)
    imp = pd.Series(pi.importances_mean, index=FEATURE_NAMES).sort_values(ascending=False)
    imp.to_csv(ROOT / "reports" / "permutation_importance.csv", header=["importance"])
    plt.figure(figsize=(8, 6)); imp.head(15)[::-1].plot.barh(color="#C44E52")
    plt.xlabel("Drop in F1 when feature is shuffled"); plt.title(f"Global feature importance - {best_name}")
    plt.tight_layout(); plt.savefig(FIG / "11_permutation_importance.png", dpi=150); plt.close()

    background = X.loc[y == 0].median()
    bundle = {"model": final, "model_name": best_name, "feature_names": FEATURE_NAMES, "background": background,
              "thresholds": {"low": 0.35, "high": 0.65}, "test_metrics": fm,
              "train_stats": {"n": len(df), "phish_share": float(y.mean())}}
    joblib.dump(bundle, ROOT / "models" / "healthphish_model.joblib")

    summary = {"dataset_size": len(df), "phishing_share": float(y.mean()), "n_features": len(FEATURE_NAMES),
               "final_model": best_name, "final_test_metrics": fm, "brier": brier,
               "loto_mean": loto_summary.round(4).to_dict(), "top_correlated_features": top_corr.head(10).round(3).to_dict(),
               "top_permutation_features": imp.head(10).round(4).to_dict(), "runtime_sec": round(time.time() - t0, 1)}
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"\nFinal model: {best_name} | calibrated test F1 {fm['f1']:.4f} | Brier {brier} | {time.time()-t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--public-csv", default=None)
    ap.add_argument("--url-col", default="url")
    ap.add_argument("--label-col", default="label")
    a = ap.parse_args()
    main(a.public_csv, a.url_col, a.label_col)
