from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


FEATURES_CSV = Path("data/processed/brca_hallmark_ssgsea_scores.csv")
LABELS_CSV   = Path("data/processed/brca_pam50_labels.csv")

OUT_DIR = Path("runs/subtype")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def tcga_patient_id(barcode: str) -> str | None:
    if not isinstance(barcode, str) or "TCGA" not in barcode:
        return None
    parts = barcode.split("-")
    return "-".join(parts[:3]) if len(parts) >= 3 else None


def normalize_pam50_label(x) -> str | None:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    s = str(x).strip()
    if s == "" or s.lower() in {"na", "nan", "none", "unknown", "not reported"}:
        return None

    s_low = s.lower()
    if "luminal a" in s_low or s_low == "luma":
        return "LumA"
    if "luminal b" in s_low or s_low == "lumb":
        return "LumB"
    if "basal" in s_low:
        return "Basal"
    if "her2" in s_low or "her-2" in s_low:
        return "HER2"
    if "normal" in s_low:
        return "Normal"
    return None


def main():
    if not FEATURES_CSV.exists():
        raise FileNotFoundError(f"Missing features file: {FEATURES_CSV}")
    if not LABELS_CSV.exists():
        raise FileNotFoundError(f"Missing labels file: {LABELS_CSV}")

    print(f"[LOAD] Features: {FEATURES_CSV}")
    feats = pd.read_csv(FEATURES_CSV)

    # Ensure we have sample_id
    if "sample_id" not in feats.columns:
        feats.rename(columns={feats.columns[0]: "sample_id"}, inplace=True)

    feats["patient_id"] = feats["sample_id"].apply(tcga_patient_id)

    print(f"[LOAD] Labels: {LABELS_CSV}")
    lab = pd.read_csv(LABELS_CSV)

    if "sample_id" not in lab.columns:
        lab.rename(columns={lab.columns[0]: "sample_id"}, inplace=True)

    if "patient_id" not in lab.columns:
        lab["patient_id"] = lab["sample_id"].apply(tcga_patient_id)

    if "pam50" not in lab.columns:
        raise KeyError("Expected a 'pam50' column in labels CSV.")

    lab["pam50"] = lab["pam50"].apply(normalize_pam50_label)

    # Merge by sample_id first (best), fallback to patient_id if needed
    df = feats.merge(lab[["sample_id", "patient_id", "pam50"]], on="sample_id", how="left")
    miss_rate = df["pam50"].isna().mean()
    if miss_rate > 0.5:
        print(f"[WARN] High missing PAM50 after sample_id merge ({miss_rate:.2%}). Retrying by patient_id...")
        df = feats.merge(lab[["patient_id", "pam50"]], on="patient_id", how="left")

    before = len(df)
    df = df.dropna(subset=["pam50"]).copy()
    after = len(df)
    print(f"[MERGE] Rows with PAM50 labels: {after}/{before}")

    # ---- KEY FIX: keep ONLY numeric pathway columns ----
    non_feature_cols = {"sample_id", "patient_id", "pam50"}
    candidate_cols = [c for c in df.columns if c not in non_feature_cols]

    # Convert to numeric where possible; strings become NaN
    X_all = df[candidate_cols].apply(pd.to_numeric, errors="coerce")

    # Drop columns that are entirely NaN (non-numeric like TCGA-BH-A18H)
    keep_cols = X_all.columns[X_all.notna().any(axis=0)].tolist()
    X = X_all[keep_cols]

    # Drop rows with any missing values (should be rare for ssGSEA)
    # If you want, you can do imputation instead.
    row_before = len(X)
    mask_complete = X.notna().all(axis=1)
    X = X.loc[mask_complete].copy()
    y = df.loc[mask_complete, "pam50"].astype(str).copy()

    print(f"[FEATURES] Candidate cols: {len(candidate_cols)} | Numeric kept: {len(keep_cols)}")
    print(f"[ROWS] After dropping missing feature rows: {len(X)}/{row_before}")
    print("[CLASSES]", y.value_counts().to_dict())
    print(f"[DATA] X: {X.shape}")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=5000,
                solver="lbfgs",
                class_weight="balanced",
            )),
        ]
    )

    print("[TRAIN] LogisticRegression (multinomial, balanced)")
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    labels_sorted = sorted(y.unique().tolist())
    cm = confusion_matrix(y_test, y_pred, labels=labels_sorted)

    print("\n=== PAM50 Subtype Classification ===")
    print(f"Accuracy: {acc:.4f}\n")
    print("Labels:", labels_sorted)
    print("Confusion matrix (rows=true, cols=pred):")
    print(cm)
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, labels=labels_sorted))

    # Save artifacts
    import joblib
    model_path = OUT_DIR / "pam50_logreg_pathways.joblib"
    joblib.dump(clf, model_path)
    print(f"[SAVE] Model -> {model_path}")

    feats_path = OUT_DIR / "pam50_feature_columns.txt"
    feats_path.write_text("\n".join(keep_cols), encoding="utf-8")
    print(f"[SAVE] Features -> {feats_path}")


if __name__ == "__main__":
    main()
