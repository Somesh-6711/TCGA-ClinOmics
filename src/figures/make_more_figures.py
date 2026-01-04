
from __future__ import annotations

from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from lifelines import KaplanMeierFitter
    HAS_LIFELINES = True
except Exception:
    HAS_LIFELINES = False


ROOT = Path(".")
OUT_DIR = ROOT / "outputs"

RISK_SCORES = ROOT / "runs" / "survival" / "brca_risk_scores.csv"
PAM50_LABELS = ROOT / "data" / "processed" / "brca_pam50_labels.csv"

COX_RISK = OUT_DIR / "cox_top_risk_pathways.csv"
COX_PROT = OUT_DIR / "cox_top_protective_pathways.csv"


def _safe_filename(name: str) -> str:
    name = name.strip()
    name = re.sub(r"\s+", "_", name)
    name = re.sub(r"[^A-Za-z0-9_.-]+", "", name)
    return name


def normalize_pam50(x: str) -> str:
    """Normalize PAM50 labels to a consistent set."""
    if pd.isna(x):
        return np.nan
    s = str(x).strip()

    # Common variants
    mapping = {
        "Her2": "HER2",
        "HER2": "HER2",
        "Basal": "Basal",
        "Basal-like": "Basal",
        "LumA": "LumA",
        "LumB": "LumB",
        "Normal": "Normal",
        "Normal-like": "Normal",
    }
    return mapping.get(s, s)


# -----------------------------
# 1) Cox forest plot (top pathways)
# -----------------------------
def make_cox_forest_plot(top_each: int = 10) -> None:
    if not COX_RISK.exists() or not COX_PROT.exists():
        print(f"[SKIP] Cox top tables not found. Expected:\n- {COX_RISK}\n- {COX_PROT}")
        return

    risk = pd.read_csv(COX_RISK)
    prot = pd.read_csv(COX_PROT)

    needed = {"pathway", "HR", "HR_lower_95", "HR_upper_95", "p"}
    for df, name in [(risk, "risk"), (prot, "protective")]:
        missing = needed - set(df.columns)
        if missing:
            print(f"[SKIP] {name} table missing columns: {sorted(missing)}. Found: {df.columns.tolist()}")
            return

    # Take top N from each side
    risk = risk.sort_values("HR", ascending=False).head(top_each)
    prot = prot.sort_values("HR", ascending=True).head(top_each)

    df = pd.concat([risk, prot], ignore_index=True)
    df["pathway"] = df["pathway"].astype(str)
    df["HR"] = df["HR"].astype(float)
    df["HR_lower_95"] = df["HR_lower_95"].astype(float)
    df["HR_upper_95"] = df["HR_upper_95"].astype(float)
    df["p"] = pd.to_numeric(df["p"], errors="coerce")

    # Sort so protective at bottom, risky at top (by HR)
    df = df.sort_values("HR", ascending=True).reset_index(drop=True)

    y = np.arange(len(df))
    hr = df["HR"].values
    lo = df["HR_lower_95"].values
    hi = df["HR_upper_95"].values

    fig = plt.figure(figsize=(10, 0.45 * len(df) + 2.5))
    ax = fig.add_subplot(111)

    # Error bars (horizontal)
    ax.errorbar(
        hr,
        y,
        xerr=[hr - lo, hi - hr],
        fmt="o",
        capsize=3,
        markersize=5,
        linewidth=1.2,
    )

    ax.axvline(1.0, linestyle="--", linewidth=1.2)
    ax.set_yticks(y)
    ax.set_yticklabels(df["pathway"].tolist(), fontsize=9)
    ax.set_xlabel("Hazard Ratio (HR) with 95% CI")
    ax.set_title("CoxPH (Pathway ssGSEA): Top Protective vs Risk Pathways")

    # Use log scale for HR to make symmetric around 1.0
    ax.set_xscale("log")

    # Annotate p-values lightly (optional)
    # Keep it short so it doesn't clutter
    for i, p in enumerate(df["p"].values):
        if np.isfinite(p) and p < 0.05:
            ax.text(hi[i] * 1.05, y[i], f"p={p:.3g}", va="center", fontsize=8)

    fig.tight_layout()
    out_path = OUT_DIR / "cox_forest_top20.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"[SAVE] {out_path}")


# -----------------------------
# 2) KM risk stratification within PAM50 subtype
# -----------------------------
def make_km_within_subtype(min_n: int = 25, min_events: int = 5) -> None:
    if not HAS_LIFELINES:
        print("[SKIP] lifelines not installed. Install: pip install lifelines")
        return

    if not RISK_SCORES.exists():
        print(f"[SKIP] Missing risk scores: {RISK_SCORES}")
        return
    if not PAM50_LABELS.exists():
        print(f"[SKIP] Missing PAM50 labels: {PAM50_LABELS}")
        return

    risk = pd.read_csv(RISK_SCORES)
    labels = pd.read_csv(PAM50_LABELS)

    needed_risk = {"patient_id", "time", "event", "risk_score"}
    missing_risk = needed_risk - set(risk.columns)
    if missing_risk:
        print(f"[SKIP] Risk file missing columns: {sorted(missing_risk)}. Found: {risk.columns.tolist()}")
        return

    needed_lbl = {"patient_id", "pam50"}
    missing_lbl = needed_lbl - set(labels.columns)
    if missing_lbl:
        print(f"[SKIP] Labels file missing columns: {sorted(missing_lbl)}. Found: {labels.columns.tolist()}")
        return

    labels["pam50"] = labels["pam50"].apply(normalize_pam50)

    df = risk.merge(labels[["patient_id", "pam50"]], on="patient_id", how="inner")
    df = df.dropna(subset=["pam50", "time", "event", "risk_score"]).copy()

    # Ensure types
    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    df["event"] = pd.to_numeric(df["event"], errors="coerce").astype(int)
    df["risk_score"] = pd.to_numeric(df["risk_score"], errors="coerce")

    df = df.dropna(subset=["time", "event", "risk_score"])

    print(f"[MERGE] Survival+PAM50 rows: {len(df)} | Patients: {df['patient_id'].nunique()}")

    kmf = KaplanMeierFitter()

    # Generate per-subtype KM plots
    for subtype in sorted(df["pam50"].unique()):
        sub = df[df["pam50"] == subtype].copy()
        n = len(sub)
        events = int(sub["event"].sum())

        if n < min_n or events < min_events:
            print(f"[SKIP] {subtype}: n={n}, events={events} (min_n={min_n}, min_events={min_events})")
            continue

        # Risk split within subtype (median)
        med = float(sub["risk_score"].median())
        sub["risk_group"] = np.where(sub["risk_score"] >= med, "High risk", "Low risk")

        fig = plt.figure(figsize=(8.2, 6.2))
        ax = fig.add_subplot(111)

        for grp in ["Low risk", "High risk"]:
            g = sub[sub["risk_group"] == grp]
            if len(g) == 0:
                continue
            kmf.fit(durations=g["time"], event_observed=g["event"], label=f"{grp} (n={len(g)})")
            kmf.plot(ax=ax, linewidth=2)

        ax.set_title(f"Kaplan–Meier within PAM50 subtype: {subtype}")
        ax.set_xlabel("Time (days)")
        ax.set_ylabel("Survival probability")
        ax.grid(True, alpha=0.25)

        out_path = OUT_DIR / f"km_risk_within_pam50_{_safe_filename(subtype)}.png"
        fig.tight_layout()
        fig.savefig(out_path, dpi=220)
        plt.close(fig)
        print(f"[SAVE] {out_path}  (median risk={med:.4f}, n={n}, events={events})")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[RUN] Extra research-grade figures...")
    make_cox_forest_plot(top_each=10)
    make_km_within_subtype(min_n=25, min_events=5)
    print("\n[DONE] Extra figures saved in ./outputs/")


if __name__ == "__main__":
    main()
