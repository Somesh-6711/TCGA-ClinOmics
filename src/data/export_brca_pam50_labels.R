# src/data/export_brca_pam50_labels.R
suppressPackageStartupMessages({
  library(SummarizedExperiment)
  library(data.table)
})

in_rds <- "data/raw/brca_expression_se.rds"
out_csv <- "data/processed/brca_pam50_labels.csv"

dir.create("data/processed", showWarnings = FALSE, recursive = TRUE)

cat("[LOAD]", in_rds, "\n")
se <- readRDS(in_rds)

cd <- as.data.frame(colData(se))

# Try a few likely column names (your inspect output showed paper_BRCA_Subtype_PAM50)
pam_candidates <- c(
  "paper_BRCA_Subtype_PAM50",
  "BRCA_Subtype_PAM50",
  "PAM50",
  "pam50"
)
pam_col <- pam_candidates[pam_candidates %in% colnames(cd)][1]

if (is.na(pam_col)) {
  # fallback: any column containing PAM50
  hits <- grep("pam50", colnames(cd), ignore.case = TRUE, value = TRUE)
  if (length(hits) == 0) {
    stop("No PAM50 column found in colData(se).")
  }
  pam_col <- hits[1]
}

cat("[INFO] Using PAM50 column:", pam_col, "\n")

# Use 'barcode' if present; otherwise use colnames(se)
sample_id <- if ("barcode" %in% colnames(cd)) as.character(cd$barcode) else colnames(se)

labels <- data.table(
  sample_id = sample_id,
  patient_id = if ("patient" %in% colnames(cd)) as.character(cd$patient) else NA_character_,
  pam50 = as.character(cd[[pam_col]])
)

# keep non-empty labels
labels <- labels[!is.na(pam50) & pam50 != ""]
fwrite(labels, out_csv)

cat("[SAVE]", out_csv, "\n")
cat("[DONE] Rows:", nrow(labels), "\n")
