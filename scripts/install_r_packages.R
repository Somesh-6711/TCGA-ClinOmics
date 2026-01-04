if (!requireNamespace("BiocManager", quietly = TRUE)) {
  install.packages("BiocManager", repos = "https://cloud.r-project.org")
}

cran_pkgs <- c("tidyverse", "data.table", "yaml")
for (p in cran_pkgs) {
  if (!requireNamespace(p, quietly = TRUE)) install.packages(p, repos = "https://cloud.r-project.org")
}

bioc_pkgs <- c(
  "TCGAbiolinks",
  "SummarizedExperiment",
  "DESeq2",
  "edgeR",
  "GSVA",
  "msigdbr",
  "survival",
  "survminer",
  "glmnet"
)

for (p in bioc_pkgs) {
  if (!requireNamespace(p, quietly = TRUE)) BiocManager::install(p, ask = FALSE, update = FALSE)
}

message("[OK] R/Bioconductor packages installed.")
