suppressPackageStartupMessages({
  library(TCGAbiolinks)
  library(SummarizedExperiment)
  library(data.table)
})

PROJECT   <- "TCGA-BRCA"
DATA_TYPE <- "Gene Expression Quantification"
WORKFLOW  <- "STAR - Counts"

# -----------------------------
# Config (edit as needed)
# -----------------------------
DEV_MODE   <- TRUE
MAX_CASES  <- 400      # you already used 400 successfully
SAMPLE_TYPE <- c("Primary Tumor")

OUT_DIR <- "data/raw"
dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)

EXPR_RDS   <- file.path(OUT_DIR, "brca_expression_se.rds")
CLIN_CSV   <- file.path(OUT_DIR, "brca_clinical.csv")
CASES_TXT  <- file.path(OUT_DIR, "brca_cases_used.txt")

# -----------------------------
# Helpers
# -----------------------------
safe_flatten_col <- function(x) {
  # Convert list columns (including NULL elements) into safe character strings
  if (!is.list(x)) return(x)

  vapply(x, function(el) {
    if (is.null(el)) return(NA_character_)
    if (length(el) == 0) return(NA_character_)
    if (is.atomic(el)) return(paste(el, collapse = ";"))
    # if nested list / complex object -> stringify
    return(paste(capture.output(str(el)), collapse = " "))
  }, FUN.VALUE = character(1))
}

sanitize_for_csv <- function(df) {
  df <- as.data.frame(df, stringsAsFactors = FALSE)

  for (nm in names(df)) {
    if (is.list(df[[nm]])) {
      df[[nm]] <- safe_flatten_col(df[[nm]])
    }
  }

  df
}

# -----------------------------
# 1) Expression
# -----------------------------
cat("[1/3] Querying expression...\n")
q_all <- GDCquery(
  project       = PROJECT,
  data.category = "Transcriptome Profiling",
  data.type     = DATA_TYPE,
  workflow.type = WORKFLOW,
  sample.type   = SAMPLE_TYPE
)

# Get unique case barcodes from query results
# TCGAbiolinks stores results inside q_all$results; extract barcodes robustly
all_barcodes <- unique(getResults(q_all, cols = "cases"))
all_barcodes <- all_barcodes[!is.na(all_barcodes)]

if (DEV_MODE) {
  cat(sprintf("[INFO] DEV MODE: limiting to %d cases\n", MAX_CASES))
  all_barcodes <- head(all_barcodes, MAX_CASES)
}

writeLines(all_barcodes, CASES_TXT)

cat("[INFO] Re-querying with selected barcodes...\n")
q <- GDCquery(
  project       = PROJECT,
  data.category = "Transcriptome Profiling",
  data.type     = DATA_TYPE,
  workflow.type = WORKFLOW,
  barcode       = all_barcodes,
  sample.type   = SAMPLE_TYPE
)

cat("[2/3] Downloading expression...\n")
GDCdownload(q)

cat("[3/3] Preparing expression... (memory-safe)\n")
se <- GDCprepare(q)
saveRDS(se, EXPR_RDS)
cat(sprintf("[SAVE] %s\n", EXPR_RDS))

rm(se); gc()

# -----------------------------
# 2) Clinical
# -----------------------------
cat("[CLIN] Downloading clinical...\n")
clin <- GDCquery_clinic(project = PROJECT, type = "clinical")

# Make sure it is a data.frame
clin_df <- as.data.frame(clin, stringsAsFactors = FALSE)

# Sanitize list / NULL columns so CSV export always works
clin_df <- sanitize_for_csv(clin_df)

# Write using data.table::fwrite (fast + stable now)
data.table::fwrite(clin_df, file = CLIN_CSV)
cat(sprintf("[SAVE] %s\n", CLIN_CSV))

cat("[DONE] BRCA expression + clinical download complete.\n")
cat(sprintf("Cases used: %s\n", CASES_TXT))
