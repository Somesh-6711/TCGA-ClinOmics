# TCGA-ClinOmics 🧬  
**Cancer Genomics from TCGA RNA-seq → Pathway Features → PAM50 Subtype + Survival Risk**

TCGA-ClinOmics is a **research-style hybrid R + Python pipeline** that downloads TCGA breast cancer RNA-seq data, converts expression into **Hallmark pathway activities (ssGSEA)**, trains:

- 🧠 **PAM50 subtype classifier** (multiclass)
- ⏳ **Cox survival model** to stratify patients into **high vs low risk**
- 📌 **Interpretability outputs**: top risk/protective pathways (HR + CI), volcano plot, PCA/UMAP, confusion matrix, Kaplan–Meier curves

> Why pathways?  
> Instead of modeling ~60k genes directly, we aggregate expression into **biologically interpretable pathway scores**, making the model easier to explain and more “clinic + research friendly”.

---

## Table of Contents
- [Project Highlights](#project-highlights)
- [Dataset](#dataset)
- [Pipeline Overview](#pipeline-overview)
- [Results](#results)
- [Interpretation](#interpretation)
- [How to Run](#how-to-run)
- [Repo Structure](#repo-structure)
- [Notes on Reproducibility](#notes-on-reproducibility)
- [Future Extensions](#future-extensions)

---

## Project Highlights
✅ **Hybrid R + Python** (classic bioinformatics + ML)  
✅ **TCGA BRCA** RNA-seq (GDC via `TCGAbiolinks`)  
✅ **Hallmark gene sets** → **ssGSEA pathway features**  
✅ **PAM50 subtype classification** + confusion matrix  
✅ **Survival risk modeling** (CoxPH) + KM curves  
✅ **Research-grade interpretation**: HR + CI tables + volcano plot  
✅ **Low-memory friendly “DEV MODE”** option (subset of cases)

---

## Dataset
- **Cancer type:** TCGA-BRCA (Breast Invasive Carcinoma)
- **Data type:** RNA-seq expression (TPM) + clinical survival metadata
- **Download method:** GDC via `TCGAbiolinks` (R)

⚠️ **Important:** TCGA raw downloads can be large.  
This repo **does not** require pushing datasets to GitHub; only small processed artifacts + figures should be committed.

---

## Pipeline Overview

```
flowchart LR
    A[TCGA BRCA RNA-seq (TPM)] --> B[Preprocess + filter samples]
    B --> C[Hallmark gene sets (MSigDB)]
    C --> D[ssGSEA / GSVA pathway scores]
    D --> E[PAM50 subtype classifier (Python)]
    D --> F[Cox survival model (Python)]
    E --> G[Confusion matrix + PCA/UMAP by subtype]
    F --> H[Risk scores + KM curves + Volcano plot]
```

## What the pipeline produces

brca_expression_se.rds (SummarizedExperiment; local only)

brca_hallmark_ssgsea_scores.csv (pathway feature matrix)

brca_pam50_labels.csv (PAM50 labels exported from SE colData)

Trained models + feature lists under runs/

Publication-style plots under outputs/

## Results
1) ### PAM50 Subtype Classification (Pathway Features)

Model: Logistic Regression (multinomial, class-balanced)

Features: 50 Hallmark pathways

Split: train_test_split(test_size=0.2, random_state=42, stratify=y)

Observed performance (your latest run):

Accuracy ≈ 0.82

Strongest classes: LumA, Basal

Hardest class: Normal-like (very few samples)

<p align="center"> <img src="outputs/pam50_confusion_matrix.png" width="650"> </p> <p align="center"><i>PAM50 confusion matrix using Hallmark ssGSEA pathway features.</i></p>

2) ### Survival Risk Modeling (Cox Proportional Hazards)

Model: lifelines.CoxPHFitter(penalizer=0.1)

Inputs: Hallmark pathway features

Output: risk_score per patient

Metric: C-index ≈ 0.774 (your run)

<p align="center"> <img src="outputs/tcga_km_high_low_risk.png" width="650"> </p> <p align="center"><i>Kaplan–Meier survival curve stratified by Cox risk score (high vs low risk).</i></p>
Interpretation


### A) Pathways driving risk (HR + 95% CI)

We export ranked tables:

outputs/cox_top_risk_pathways.csv (HR > 1 increases risk)

outputs/cox_top_protective_pathways.csv (HR < 1 protective)

Each table includes: HR, 95% CI, p-value, Cox coefficient.


### B) Volcano plot (coef vs -log10(p))
<p align="center"> <img src="outputs/cox_volcano.png" width="760"> </p> <p align="center"><i>Cox volcano plot showing pathway coefficients and significance.</i></p>

### C) Forest plot (Top 20 pathways)
<p align="center"> <img src="outputs/cox_forest_top20.png" width="760"> </p> <p align="center"><i>Forest plot for top pathways with hazard ratios and 95% confidence intervals.</i></p>

### D) PCA / UMAP visualizations

PCA colored by PAM50

<p align="center"> <img src="outputs/pca_by_pam50.png" width="760"> </p>

UMAP colored by PAM50

<p align="center"> <img src="outputs/umap_by_pam50.png" width="760"> </p>

PCA colored by Cox risk group

<p align="center"> <img src="outputs/pca_by_risk_group.png" width="760"> </p>

UMAP colored by Cox risk group

<p align="center"> <img src="outputs/umap_by_risk_group.png" width="760"> </p>

### E) Does subtype correlate with predicted risk?
<p align="center"> <img src="outputs/risk_by_pam50_boxplot.png" width="760"> </p> <p align="center"><i>Distribution of Cox risk scores across PAM50 subtypes.</i></p>

### F) Kaplan–Meier by PAM50 (descriptive)
<p align="center"> <img src="outputs/km_by_pam50.png" width="760"> </p> <p align="center"><i>Kaplan–Meier curves by PAM50 subtype.</i></p>

### G) Risk stratification within subtype (extra)

These show whether the Cox risk score still separates survival inside a given PAM50 group:

<p align="center"> <img src="outputs/km_risk_within_pam50_Basal.png" width="760"> </p> <p align="center"> <img src="outputs/km_risk_within_pam50_LumA.png" width="760"> </p> <p align="center"> <img src="outputs/km_risk_within_pam50_LumB.png" width="760"> </p>

## Notes on Reproducibility

TCGA queries can change over time; your script pins to workflow type and sample type.

Survival endpoints often contain missingness; your pipeline is designed to be robust and drop invalid rows.

Pathway features reduce dimensionality and improve interpretability compared to gene-level modeling.

## Future Extensions

🔥 Add mutation features (MAF) + integrate with expression pathways

🧠 Deep survival model (DeepSurv / pycox) + compare to CoxPH

✅ External validation (METABRIC or GEO)

🧪 Model calibration (risk calibration curves)

📦 Streamlit demo: upload pathway scores → subtype + risk prediction

🧬 Multi-cancer generalization: BRCA + LUAD + GBM (as separate configs)