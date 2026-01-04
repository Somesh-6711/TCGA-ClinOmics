
suppressPackageStartupMessages({
  library(SummarizedExperiment)
  library(GSVA)
  library(msigdbr)
  library(data.table)
  library(Matrix)
  library(arrow)
})

# ---------------------------
# Config
# ---------------------------
SE_PATH <- "data/raw/brca_expression_se.rds"
OUT_DIR <- "data/processed"
dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)

ASSAY_NAME <- "tpm_unstrand"   # from your inspect output
MIN_GS_SIZE <- 10
MAX_GS_SIZE <- 500

OUT_CSV     <- file.path(OUT_DIR, "brca_hallmark_ssgsea_scores.csv")
OUT_PARQUET <- file.path(OUT_DIR, "brca_hallmark_ssgsea_scores.parquet")
OUT_RDS     <- file.path(OUT_DIR, "brca_hallmark_ssgsea_scores.rds")

cat("[LOAD]", SE_PATH, "\n")
se <- readRDS(SE_PATH)

if (!ASSAY_NAME %in% assayNames(se)) {
  stop(sprintf("Assay '%s' not found. Available assays: %s",
               ASSAY_NAME, paste(assayNames(se), collapse=", ")))
}
cat("[ASSAY] Using assay:", ASSAY_NAME, "\n")

# ---------------------------
# 1) Build expression matrix (genes x samples)
# ---------------------------
expr <- assay(se, ASSAY_NAME)

# Convert sparse -> dense only if needed later; keep as matrix now
if (inherits(expr, "dgCMatrix")) {
  expr <- as.matrix(expr)
}

# Prefer gene symbols using rowData(se)$gene_name
rd <- rowData(se)
if (!"gene_name" %in% colnames(rd)) {
  stop("rowData(se) does not contain 'gene_name'. Cannot map to symbols.")
}
gene_sym <- as.character(rd$gene_name)

# drop missing symbols
keep <- !is.na(gene_sym) & gene_sym != ""
expr <- expr[keep, , drop = FALSE]
gene_sym <- gene_sym[keep]

# handle duplicated symbols (keep the row with highest variance)
if (any(duplicated(gene_sym))) {
  vars <- apply(expr, 1, var, na.rm = TRUE)
  dt <- data.table(idx = seq_along(gene_sym), sym = gene_sym, var = vars)
  dt <- dt[order(sym, -var)]
  dt <- dt[!duplicated(sym)]
  expr <- expr[dt$idx, , drop = FALSE]
  rownames(expr) <- dt$sym
} else {
  rownames(expr) <- gene_sym
}

# log-transform (TPM is non-negative)
expr <- log2(expr + 1)

cat(sprintf("[META] Samples: %d | Genes (unique symbols): %d\n",
            ncol(expr), nrow(expr)))

# ---------------------------
# 2) Load Hallmark gene sets (MSigDB H)
# ---------------------------
cat("[MSIGDB] Loading Hallmark gene sets...\n")
msig <- msigdbr(species = "Homo sapiens", collection = "H")

gs_list <- split(msig$gene_symbol, msig$gs_name)

# keep gene sets with enough overlap
overlap_counts <- vapply(gs_list, function(gs) sum(gs %in% rownames(expr)), integer(1))
gs_list <- gs_list[overlap_counts >= MIN_GS_SIZE & overlap_counts <= MAX_GS_SIZE]

if (length(gs_list) == 0) stop("No gene sets passed overlap/size filters.")
cat(sprintf("[MSIGDB] Gene sets kept: %d (min=%d, max=%d)\n",
            length(gs_list), MIN_GS_SIZE, MAX_GS_SIZE))

# Optionally reduce expression matrix to only genes present in kept gene sets (saves memory)
genes_in_sets <- unique(unlist(gs_list, use.names = FALSE))
expr <- expr[rownames(expr) %in% genes_in_sets, , drop = FALSE]
cat(sprintf("[FILTER] After restricting to Hallmark genes: Genes=%d\n", nrow(expr)))

# ---------------------------
# 3) ssGSEA via NEW GSVA API (Bioc >= 3.18)
# ---------------------------
cat("[GSVA] Running ssGSEA (new GSVA API)...\n")

# New API requires a parameter object (ssgseaParam) then gsva(param)
sspar <- ssgseaParam(
  exprData = expr,
  geneSets = gs_list,
  minSize  = MIN_GS_SIZE,
  maxSize  = MAX_GS_SIZE,
  normalize = TRUE
)

scores <- gsva(sspar, verbose = FALSE)  # returns matrix if input is matrix
# Ensure plain matrix
scores <- as.matrix(scores)

cat(sprintf("[DONE] ssGSEA scores: pathways=%d | samples=%d\n",
            nrow(scores), ncol(scores)))

# ---------------------------
# 4) Save outputs
# ---------------------------
# Save as long-friendly wide table: sample_id as first column
out_dt <- as.data.table(t(scores), keep.rownames = "sample_id")
fwrite(out_dt, OUT_CSV)
cat("[SAVE]", OUT_CSV, "\n")

write_parquet(out_dt, OUT_PARQUET)
cat("[SAVE]", OUT_PARQUET, "\n")

saveRDS(scores, OUT_RDS)
cat("[SAVE]", OUT_RDS, "\n")
