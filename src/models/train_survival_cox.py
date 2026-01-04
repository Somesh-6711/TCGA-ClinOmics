from __future__ import annotations

import re
from pathlib import Path
from typing import Optional, Tuple, List

import numpy as np
import pandas as pd

from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index
import matplotlib.pyplot as plt
import joblib


FEATURES_PATH = Path("data/processed/brca_hallmark_ssgsea_scores.csv")
CLIN_PATH = Path("data/raw/brca_clinical.csv")

RUN_DIR = Path("runs/survival")
RUN_DIR.mkdir(parents=True, exist_ok=True)

OUT_DIR = Path("outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = RUN_DIR / "cox_pathways.joblib"
FEATURE_LIST_PATH = RUN_DIR / "cox_feature_columns.txt"
RISK_CSV_PATH = RUN_DIR / "brca_risk_scores.csv"
KM_PNG_PATH = OUT_DIR / "tcga_km_high_low_risk.png"


def _normalize_patient_id(x: str) -> str:
    """
    Convert TCGA sample or patient barcode to patient-level ID: TCGA-XX-YYYY
    Example: TCGA-BH-A18H-01A-... -> TCGA-BH-A18H
    """
    if pd.isna(x):
        return ""
    x = str(x).strip()
    m = re.match(r"^(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})", x)
    if m:
        return m.group(1)
    return x


def _find_first_existing_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    cols = set(df.columns)
    for c in candidates:
        if c in cols:
            return c
    # also try case-insensitive match
    lower_map = {col.lower(): col for col in df.columns}
    for c in candidates:
        if c.lower() in lower_map:
            return lower_map[c.lower()]
    return None


def infer_survival_columns(clin: pd.DataFrame) -> Tuple[Optional[str], Optional[str], str]:
    """
    Returns (days_to_death_col, days_to_last_followup_col, vital_status_col)
    We'll derive:
      event = 1 if dead else 0
      time  = days_to_death if dead else days_to_last_follow_up
    """
    vital_col = _find_first_existing_col(clin, ["vital_status", "paper_vital_status"])
    if vital_col is None:
        raise KeyError(
            "Could not find vital_status column. Tried: vital_status, paper_vital_status."
        )

    death_col = _find_first_existing_col(clin, ["days_to_death", "paper_days_to_death"])
    follow_col = _find_first_existing_col(
        clin,
        ["days_to_last_follow_up", "days_to_last_followup", "paper_days_to_last_followup", "paper_days_to_last_follow_up"]
    )

    # fallback: any days_to_*follow* column
    if follow_col is None:
        cand = [c for c in clin.columns if ("days_to" in c.lower() and "follow" in c.lower())]
        follow_col = cand[0] if cand else None

    if death_col is None and follow_col is None:
        raise KeyError(
            "Could not find survival time columns. Expected days_to_death and/or days_to_last_follow_up "
            "(or paper_ equivalents)."
        )

    return death_col, follow_col, vital_col


def build_survival_table(feats: pd.DataFrame, clin: pd.DataFrame) -> pd.DataFrame:
    """
    Merge features with clinical at patient level + create time/event columns.
    """
    # Features ID column: your file has sample_id
    feat_id_col = _find_first_existing_col(
        feats,
        ["sample_id", "barcode", "patient", "submitter_id", "bcr_patient_barcode", "sample_submitter_id", "sample"]
    )
    if feat_id_col is None:
        raise KeyError(f"Could not find an ID column in features. Columns: {feats.columns.tolist()}")

    # Clinical ID column: prefer submitter_id or bcr_patient_barcode
    clin_id_col = _find_first_existing_col(clin, ["submitter_id", "bcr_patient_barcode", "patient", "barcode"])
    if clin_id_col is None:
        raise KeyError(f"Could not find an ID column in clinical. Columns: {clin.columns.tolist()}")

    feats = feats.copy()
    clin = clin.copy()

    feats["patient_id"] = feats[feat_id_col].map(_normalize_patient_id)
    clin["patient_id"] = clin[clin_id_col].map(_normalize_patient_id)

    death_col, follow_col, vital_col = infer_survival_columns(clin)

    vital_raw = clin[vital_col].astype(str).str.lower()
    clin["event"] = vital_raw.isin(["dead", "deceased", "1", "true", "yes"]).astype(int)

    clin["_death_time"] = pd.to_numeric(clin[death_col], errors="coerce") if death_col else np.nan
    clin["_follow_time"] = pd.to_numeric(clin[follow_col], errors="coerce") if follow_col else np.nan

    clin["time"] = np.where(
        clin["event"].values == 1,
        clin["_death_time"].values,
        clin["_follow_time"].values
    )

    clin_keep = clin[["patient_id", "time", "event"]].drop_duplicates("patient_id")

    df = feats.merge(clin_keep, on="patient_id", how="inner")

    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    df["event"] = pd.to_numeric(df["event"], errors="coerce").fillna(0).astype(int)

    df = df.dropna(subset=["time"])
    df = df[df["time"] > 0]

    return df


def select_numeric_features(df: pd.DataFrame) -> List[str]:
    drop_cols = {"patient_id", "time", "event"}
    candidate = [c for c in df.columns if c not in drop_cols]
    numeric = []
    for c in candidate:
        if pd.api.types.is_numeric_dtype(df[c]):
            numeric.append(c)
    return numeric


def plot_km(df: pd.DataFrame, risk: pd.Series, path: Path) -> None:
    thr = float(np.median(risk.values))
    group = np.where(risk.values >= thr, "High risk", "Low risk")

    kmf = KaplanMeierFitter()
    plt.figure(figsize=(7, 5))

    for g in ["Low risk", "High risk"]:
        mask = (group == g)
        kmf.fit(df.loc[mask, "time"], event_observed=df.loc[mask, "event"], label=g)
        kmf.plot(ci_show=True)

    plt.title("Kaplan–Meier Survival: Cox Risk Groups (median split)")
    plt.xlabel("Days")
    plt.ylabel("Survival probability")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def main():
    print(f"[LOAD] Features: {FEATURES_PATH}")
    feats = pd.read_csv(FEATURES_PATH)

    print(f"[LOAD] Clinical: {CLIN_PATH}")
    clin = pd.read_csv(CLIN_PATH, low_memory=False)

    df = build_survival_table(feats, clin)
    print(f"[MERGE] Rows after merge: {len(df)}")
    print(f"[SURV] Events (death=1): {int(df['event'].sum())} / {len(df)}")

    feature_cols = select_numeric_features(df)
    print(f"[FEATURES] Numeric pathway features: {len(feature_cols)}")

    X = df[feature_cols].astype(float)
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)

    train_df = pd.concat([X.reset_index(drop=True), df[["time", "event"]].reset_index(drop=True)], axis=1)

    cph = CoxPHFitter(penalizer=0.1)
    print("[TRAIN] CoxPHFitter(penalizer=0.1)")
    cph.fit(train_df, duration_col="time", event_col="event")

    risk_scores = cph.predict_partial_hazard(train_df)
    c_index = concordance_index(train_df["time"], -risk_scores.values.ravel(), train_df["event"])

    print("\n=== Cox Survival Model (Pathway Features) ===")
    print(f"C-index: {c_index:.4f}")

    joblib.dump({"model": cph, "features": feature_cols}, MODEL_PATH)
    FEATURE_LIST_PATH.write_text("\n".join(feature_cols), encoding="utf-8")
    print(f"[SAVE] Model -> {MODEL_PATH}")
    print(f"[SAVE] Features -> {FEATURE_LIST_PATH}")

    out = df[["patient_id", "time", "event"]].copy()
    out["risk_score"] = risk_scores.values
    out.to_csv(RISK_CSV_PATH, index=False)
    print(f"[SAVE] Risk scores -> {RISK_CSV_PATH}")

    plot_km(df, out["risk_score"], KM_PNG_PATH)
    print(f"[SAVE] KM plot -> {KM_PNG_PATH}")

    summ = cph.summary.copy()
    summ["HR"] = np.exp(summ["coef"])
    summ = summ.sort_values("HR", ascending=False)

    cols_to_show = [c for c in ["HR", "coef", "se(coef)", "p", "coef lower 95%", "coef upper 95%"] if c in summ.columns]

    print("\nTop 10 pathways by HR (higher = higher risk):")
    print(summ[cols_to_show].head(10).to_string())

    summ_low = cph.summary.copy()
    summ_low["HR"] = np.exp(summ_low["coef"])
    summ_low = summ_low.sort_values("HR", ascending=True)

    print("\nTop 10 protective pathways by HR (lower = protective):")
    print(summ_low[cols_to_show].head(10).to_string())


if __name__ == "__main__":
    main()
