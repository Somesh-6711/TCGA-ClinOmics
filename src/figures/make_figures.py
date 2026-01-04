"""
Research-grade figures for TCGA-ClinOmics (BRCA):
- Confusion matrix for PAM50 classifier (pathway features)
- PCA/UMAP colored by PAM50 and by risk group
- Kaplan–Meier by PAM50
- Risk score distribution by PAM50
- Cox summary tables (HR + CI) + volcano plot

Run:
  python -m src.figures.make_figures
"""

from __future__ import annotations

import os
from pathlib import Path
import math
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

from sklearn.decomposition import PCA

try:
    import umap  # umap-learn
    HAS_UMAP = True
except Exception:
    HAS_UMAP = False

try:
    from lifelines import KaplanMeierFitter
    HAS_LIFELINES = True
except Exception:
    HAS_LIFELINES = False

try:
    import joblib
    HAS_JOBLIB = True
except Exception:
    HAS_JOBLIB = False


# -----------------------------
# Paths
# -----------------------------
ROOT = Path(".")
FEATURES_CSV = ROOT / "data" / "processed" / "brca_hallmark_ssgsea_scores.csv"
PAM50_CSV = ROOT / "data" / "processed" / "brca_pam50_labels.csv"
RISK_CSV = ROOT / "runs" / "survival" / "brca_risk_scores.csv"
COX_MODEL = ROOT / "runs" / "survival" / "cox_pathways.joblib"

OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------
# Helpers
# -----------------------------
def ensure_exists(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")


def standardize_pam50(x: str) -> str:
    """Normalize PAM50 labels for consistent plotting (Her2 -> HER2)."""
    if pd.isna(x):
        return x
    x = str(x).strip()
    mapping = {
        "Her2": "HER2",
        "HER2": "HER2",
        "LumA": "LumA",
        "LumB": "LumB",
        "Basal": "Basal",
        "Normal": "Normal",
        "Normal-like": "Normal",
    }
    return mapping.get(x, x)


def numeric_feature_columns(df: pd.DataFrame) -> list[str]:
    """Keep only numeric pathway features; drop obvious IDs."""
    drop_like = {"sample_id", "patient_id", "barcode", "submitter_id"}
    cols = [c for c in df.columns if c not in drop_like]
    numeric_cols = []
    for c in cols:
        if pd.api.types.is_numeric_dtype(df[c]):
            numeric_cols.append(c)
    return numeric_cols


def add_risk_group(df: pd.DataFrame, col: str = "risk_score") -> pd.DataFrame:
    med = float(df[col].median())
    df = df.copy()
    df["risk_group"] = np.where(df[col] >= med, "High risk", "Low risk")
    return df


# -----------------------------
# Load + Merge
# -----------------------------
def load_merged() -> tuple[pd.DataFrame, list[str]]:
    ensure_exists(FEATURES_CSV)
    ensure_exists(PAM50_CSV)
    ensure_exists(RISK_CSV)

    feats = pd.read_csv(FEATURES_CSV)
    pam = pd.read_csv(PAM50_CSV)
    risk = pd.read_csv(RISK_CSV)

    # Safety: ensure required columns exist
    for col in ["sample_id"]:
        if col not in feats.columns:
            raise KeyError(f"Expected '{col}' in {FEATURES_CSV}, got: {list(feats.columns)[:8]} ...")
    for col in ["patient_id", "pam50"]:
        if col not in pam.columns:
            raise KeyError(f"Expected '{col}' in {PAM50_CSV}, got: {list(pam.columns)[:8]} ...")
    for col in ["patient_id", "time", "event", "risk_score"]:
        if col not in risk.columns:
            raise KeyError(f"Expected '{col}' in {RISK_CSV}, got: {list(risk.columns)[:8]} ...")

    pam["pam50"] = pam["pam50"].apply(standardize_pam50)

    # Merge: features (sample) -> pam50 (sample->patient) -> risk (patient)
    df = feats.merge(pam, on="sample_id", how="left")
    df = df.merge(risk, on="patient_id", how="left")

    # Keep rows with labels + survival
    df = df.dropna(subset=["pam50", "time", "event", "risk_score"]).reset_index(drop=True)

    feat_cols = numeric_feature_columns(df)
    if len(feat_cols) < 10:
        raise RuntimeError(f"Too few numeric features found ({len(feat_cols)}). Columns: {df.columns.tolist()}")

    return df, feat_cols


# -----------------------------
# 1) PAM50 Confusion Matrix
# -----------------------------
def plot_pam50_confusion(df, feat_cols):
    X = df[feat_cols].values
    y = df["pam50"].astype(str).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=5000,
            class_weight="balanced",
            solver="lbfgs",
            
        ))
    ])

    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    labels = sorted(np.unique(y))
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap=None, values_format="d", colorbar=False)
    ax.set_title("PAM50 Subtype Classification — Confusion Matrix (Pathway Features)")
    fig.tight_layout()

    out = OUT_DIR / "pam50_confusion_matrix.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)

    print("\n=== PAM50 (Pathway Features) Split ===")
    print(classification_report(y_test, y_pred))
    print(f"[SAVE] {out}")


# -----------------------------
# 2) PCA / UMAP Plots
# -----------------------------
def plot_embedding_scatter(df: pd.DataFrame, feat_cols: list[str]) -> None:
    X = df[feat_cols].values
    Xs = StandardScaler().fit_transform(X)

    # PCA
    pca = PCA(n_components=2, random_state=42)
    pca_xy = pca.fit_transform(Xs)
    df_p = df.copy()
    df_p["pc1"] = pca_xy[:, 0]
    df_p["pc2"] = pca_xy[:, 1]
    df_p = add_risk_group(df_p, "risk_score")

    # PCA by subtype
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111)
    for label in sorted(df_p["pam50"].unique()):
        sub = df_p[df_p["pam50"] == label]
        ax.scatter(sub["pc1"], sub["pc2"], s=14, alpha=0.75, label=label)
    ax.set_title("PCA (Pathway Features) — Colored by PAM50 Subtype")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(markerscale=2, fontsize=9, frameon=True)
    fig.tight_layout()
    out = OUT_DIR / "pca_by_pam50.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"[SAVE] {out}")

    # PCA by risk group
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111)
    for label in ["Low risk", "High risk"]:
        sub = df_p[df_p["risk_group"] == label]
        ax.scatter(sub["pc1"], sub["pc2"], s=14, alpha=0.75, label=label)
    ax.set_title("PCA (Pathway Features) — Colored by Cox Risk Group (Median Split)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(markerscale=2, fontsize=9, frameon=True)
    fig.tight_layout()
    out = OUT_DIR / "pca_by_risk_group.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"[SAVE] {out}")

    # UMAP (optional)
    if not HAS_UMAP:
        print("[SKIP] UMAP not available (install: pip install umap-learn).")
        return

    reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.15)
    um_xy = reducer.fit_transform(Xs)
    df_u = df.copy()
    df_u["umap1"] = um_xy[:, 0]
    df_u["umap2"] = um_xy[:, 1]
    df_u = add_risk_group(df_u, "risk_score")

    # UMAP by subtype
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111)
    for label in sorted(df_u["pam50"].unique()):
        sub = df_u[df_u["pam50"] == label]
        ax.scatter(sub["umap1"], sub["umap2"], s=14, alpha=0.75, label=label)
    ax.set_title("UMAP (Pathway Features) — Colored by PAM50 Subtype")
    ax.set_xlabel("UMAP1")
    ax.set_ylabel("UMAP2")
    ax.legend(markerscale=2, fontsize=9, frameon=True)
    fig.tight_layout()
    out = OUT_DIR / "umap_by_pam50.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"[SAVE] {out}")

    # UMAP by risk group
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111)
    for label in ["Low risk", "High risk"]:
        sub = df_u[df_u["risk_group"] == label]
        ax.scatter(sub["umap1"], sub["umap2"], s=14, alpha=0.75, label=label)
    ax.set_title("UMAP (Pathway Features) — Colored by Cox Risk Group (Median Split)")
    ax.set_xlabel("UMAP1")
    ax.set_ylabel("UMAP2")
    ax.legend(markerscale=2, fontsize=9, frameon=True)
    fig.tight_layout()
    out = OUT_DIR / "umap_by_risk_group.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"[SAVE] {out}")


# -----------------------------
# 3) Kaplan–Meier by PAM50
# -----------------------------
def plot_km_by_pam50(df: pd.DataFrame) -> None:
    if not HAS_LIFELINES:
        print("[SKIP] lifelines not available (install: pip install lifelines).")
        return

    # Patient-level unique survival rows (risk file is patient-level already)
    # df may contain multiple samples per patient in some TCGA settings, so dedupe by patient_id
    d = df[["patient_id", "pam50", "time", "event"]].drop_duplicates(subset=["patient_id"]).copy()

    # Keep only reasonable groups (avoid tiny groups exploding the legend)
    counts = d["pam50"].value_counts()
    keep = counts[counts >= 10].index.tolist()
    d = d[d["pam50"].isin(keep)].copy()

    kmf = KaplanMeierFitter()

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111)

    for subtype in sorted(d["pam50"].unique()):
        sub = d[d["pam50"] == subtype]
        kmf.fit(durations=sub["time"], event_observed=sub["event"], label=f"{subtype} (n={len(sub)})")
        kmf.plot(ax=ax)

    ax.set_title("Kaplan–Meier Survival Curves — Stratified by PAM50 Subtype")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Survival probability")
    fig.tight_layout()

    out = OUT_DIR / "km_by_pam50.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"[SAVE] {out}")


# -----------------------------
# 4) Risk Score by PAM50 (Boxplot)
# -----------------------------
def plot_risk_by_pam50(df: pd.DataFrame) -> None:
    d = df[["patient_id", "pam50", "risk_score"]].drop_duplicates(subset=["patient_id"]).copy()
    counts = d["pam50"].value_counts()
    keep = counts[counts >= 10].index.tolist()
    d = d[d["pam50"].isin(keep)].copy()

    groups = [d[d["pam50"] == s]["risk_score"].values for s in sorted(d["pam50"].unique())]
    labels = sorted(d["pam50"].unique())

    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(111)
    ax.boxplot(groups, labels=labels, showfliers=False)
    ax.set_title("Cox Risk Score Distribution by PAM50 Subtype")
    ax.set_xlabel("PAM50 subtype")
    ax.set_ylabel("Risk score (linear predictor)")
    fig.tight_layout()

    out = OUT_DIR / "risk_by_pam50_boxplot.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"[SAVE] {out}")


# -----------------------------
def export_cox_tables_and_volcano() -> None:
    if not HAS_JOBLIB:
        print("[SKIP] joblib not available (install: pip install joblib).")
        return
    if not COX_MODEL.exists():
        print(f"[SKIP] Cox model not found at {COX_MODEL}.")
        return

    obj = joblib.load(COX_MODEL)

    # Handle common save formats
    cph = None
    if hasattr(obj, "summary"):
        cph = obj
    elif isinstance(obj, dict):
        for k in ["cph", "model", "cox", "cox_model"]:
            if k in obj and hasattr(obj[k], "summary"):
                cph = obj[k]
                break

    if cph is None:
        print("[SKIP] Loaded object is not a lifelines CoxPHFitter (and no dict key matched).")
        print(f"[DEBUG] Loaded type: {type(obj)}")
        if isinstance(obj, dict):
            print(f"[DEBUG] Dict keys: {list(obj.keys())}")
        return

    summ = cph.summary.copy()

    # lifelines versions differ slightly; check the core columns we need
    required = ["coef", "exp(coef)", "p", "coef lower 95%", "coef upper 95%"]
    for r in required:
        if r not in summ.columns:
            print(f"[WARN] Cox summary missing column: {r}. Columns: {summ.columns.tolist()}")
            return

    # ---- Robustly expose the covariate/index as a real column ----
    summ = summ.reset_index()

    # lifelines often calls this column "covariate", sometimes it may be "index"
    cov_col = None
    for candidate in ["covariate", "index", "variable", "term", summ.columns[0]]:
        if candidate in summ.columns:
            # prefer known names, but fall back to first column
            cov_col = candidate
            break

    if cov_col is None:
        print(f"[WARN] Could not determine covariate column after reset_index(). Columns: {summ.columns.tolist()}")
        return

    # standardize column names
    summ = summ.rename(columns={cov_col: "pathway", "exp(coef)": "HR"})

    # Some lifelines versions put covariates into the index name, not a column label;
    # ensure pathway exists
    if "pathway" not in summ.columns:
        print(f"[WARN] 'pathway' column still missing. Columns: {summ.columns.tolist()}")
        return

    # CI in log-space -> convert to HR-space
    summ["HR_lower_95"] = np.exp(summ["coef lower 95%"].astype(float))
    summ["HR_upper_95"] = np.exp(summ["coef upper 95%"].astype(float))

    top_risk = summ.sort_values("HR", ascending=False).head(20)
    top_prot = summ.sort_values("HR", ascending=True).head(20)

    out_risk = OUT_DIR / "cox_top_risk_pathways.csv"
    out_prot = OUT_DIR / "cox_top_protective_pathways.csv"
    cols_out = ["pathway", "HR", "HR_lower_95", "HR_upper_95", "p", "coef"]

    # Guard in case any column name differs unexpectedly
    missing = [c for c in cols_out if c not in summ.columns]
    if missing:
        print(f"[WARN] Missing expected output columns: {missing}. Available: {summ.columns.tolist()}")
        return

    top_risk[cols_out].to_csv(out_risk, index=False)
    top_prot[cols_out].to_csv(out_prot, index=False)
    print(f"[SAVE] {out_risk}")
    print(f"[SAVE] {out_prot}")

    # Volcano plot: coef vs -log10(p)
    pvals = summ["p"].astype(float).clip(lower=1e-300)
    neglogp = -np.log10(pvals)

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111)
    ax.scatter(summ["coef"].astype(float), neglogp, s=18, alpha=0.75)
    ax.set_title("Cox Model Volcano Plot (Pathways): coef vs -log10(p)")
    ax.set_xlabel("Cox coefficient (log hazard ratio)")
    ax.set_ylabel("-log10(p-value)")
    fig.tight_layout()

    out_vol = OUT_DIR / "cox_volcano.png"
    fig.savefig(out_vol, dpi=200)
    plt.close(fig)
    print(f"[SAVE] {out_vol}")




# -----------------------------
# Main
# -----------------------------
def main() -> None:
    warnings.filterwarnings("ignore")

    df, feat_cols = load_merged()
    print(f"[MERGE] Rows: {len(df)} | Unique patients: {df['patient_id'].nunique()} | Features: {len(feat_cols)}")

    plot_pam50_confusion(df, feat_cols)
    plot_embedding_scatter(df, feat_cols)
    plot_km_by_pam50(df)
    plot_risk_by_pam50(df)
    export_cox_tables_and_volcano()

    print("\n[DONE] Figures + tables generated in ./outputs/")


if __name__ == "__main__":
    main()
