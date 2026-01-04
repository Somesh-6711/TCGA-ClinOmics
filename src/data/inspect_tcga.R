library(SummarizedExperiment)
library(data.table)

se <- readRDS("data/raw/brca_expression_se.rds")
cat("Expression matrix (genes x samples):\n")
print(dim(assay(se)))

cat("\nRowData columns (gene annotations):\n")
print(colnames(rowData(se)))

cat("\nColData columns (sample metadata):\n")
print(colnames(colData(se)))

clin <- fread("data/raw/brca_clinical.csv")
cat("\nClinical table shape (rows x cols):\n")
print(dim(clin))
cat("\nClinical columns (first 30):\n")
print(head(colnames(clin), 30))
