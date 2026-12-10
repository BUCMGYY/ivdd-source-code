#!/usr/bin/env Rscript
# Complete GSE216445 shPIEZO1-vs-Lv-Ctrl vector. The earlier upstream script computed all genes but
# wrote only CompressionCore rows. Keep source Ensembl IDs so orthologue mapping never depends on
# upper-cased symbols.
suppressPackageStartupMessages({library(data.table); library(limma)})
input <- "/path/to/public-data/load_sig/geo/GSE216445_TPM.txt.gz"
output <- "/path/to/user-home/ivdd_pipeline/results/GSE269159_corrected/GSE216445_all_genes_limma.csv.gz"
x <- fread(input)
ctrl <- paste0("A2_", 1:4)
kd <- paste0("A3_", 1:4)
stopifnot(all(c("gene_id", "gene_name", ctrl, kd) %in% names(x)))
mat <- log2(as.matrix(x[, c(ctrl, kd), with=FALSE]) + 1)
rownames(mat) <- x$gene_id
group <- factor(c(rep("Lv_Ctrl", 4), rep("Lv_Piezo1_shRNA", 4)),
                levels=c("Lv_Ctrl", "Lv_Piezo1_shRNA"))
design <- model.matrix(~group)
fit <- eBayes(lmFit(mat, design))
tt <- topTable(fit, coef=2, number=Inf, sort.by="none")
out <- data.table(
  source_ensembl_id=rownames(tt), source_symbol=x$gene_name,
  observed_effect=tt$logFC, observed_SE=tt$logFC/tt$t,
  observed_statistic=tt$t, observed_P=tt$P.Value, observed_FDR=tt$adj.P.Val,
  average_expression=tt$AveExpr,
  contrast="shPIEZO1_vs_Lv-Ctrl_under_stretch",
  model_formula="log2(TPM+1) ~ group; coefficient Lv_Piezo1_shRNA vs Lv_Ctrl",
  n_control=4L, n_knockdown=4L
)
fwrite(out, output)
cat(sprintf("GSE216445_FULL_LIMMA_DONE rows=%d unique_ids=%d output=%s\n",
            nrow(out), uniqueN(out$source_ensembl_id), output))
