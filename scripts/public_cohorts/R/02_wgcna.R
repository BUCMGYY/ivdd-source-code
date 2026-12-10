# §4.2 canonical WGCNA (blockwiseModules) on GSE70362
suppressMessages(library(WGCNA))
options(stringsAsFactors = FALSE); enableWGCNAThreads(8)
root <- Sys.getenv("IVDD", "./ivdd_pipeline")
source(file.path(root, "scripts/R/genesets.R"))
RES <- file.path(root, "results"); FIG <- file.path(root, "figures")
MECH <- union(MECHANO_79, MECHANOSENSOR_PANEL)

d <- load_cohort("GSE70362")
# 取高变基因(top 8000), WGCNA 要求 样本 x 基因
v <- apply(d$expr, 1, var); top <- names(sort(v, decreasing = TRUE))[1:min(8000, nrow(d$expr))]
datExpr <- t(d$expr[top, ])
gsg <- goodSamplesGenes(datExpr, verbose = 0)
if (!gsg$allOK) datExpr <- datExpr[gsg$goodSamples, gsg$goodGenes]
nSamples <- nrow(datExpr)
cat("WGCNA input:", nSamples, "samples x", ncol(datExpr), "genes\n")

# 软阈
sft <- pickSoftThreshold(datExpr, powerVector = 1:20, networkType = "unsigned", verbose = 0)
power <- sft$powerEstimate; if (is.na(power)) power <- sft$fitIndices$Power[which.max(sft$fitIndices$SFT.R.sq)]
cat("soft power =", power, " (scale-free R2 =", round(max(sft$fitIndices$SFT.R.sq), 3), ")\n")

net <- blockwiseModules(datExpr, power = power, TOMType = "unsigned", minModuleSize = 30,
                        reassignThreshold = 0, mergeCutHeight = 0.25, numericLabels = TRUE,
                        maxBlockSize = 9000, saveTOMs = FALSE, verbose = 0)
moduleColors <- labels2colors(net$colors)
MEs <- orderMEs(moduleEigengenes(datExpr, moduleColors)$eigengenes)  # 用颜色命名 ME
cat("模块数(含 grey):", length(unique(moduleColors)), " sizes:\n"); print(table(moduleColors))

# 性状: 退变(二值) + 组织(NP=1/AF=0)
traits <- data.frame(Degeneration = as.numeric(d$group == "Degenerate"),
                     NP = as.numeric(d$tissue == "NP"))
mtCor <- cor(MEs, traits, use = "p")
mtP <- corPvalueStudent(mtCor, nSamples)

# 每模块力学富集(Fisher) + 与退变相关
rows <- list()
allg <- colnames(datExpr)
for (mc in setdiff(unique(moduleColors), "grey")) {
  mg <- allg[moduleColors == mc]
  me <- paste0("ME", mc)
  rD <- mtCor[me, "Degeneration"]; pD <- mtP[me, "Degeneration"]
  k <- length(intersect(mg, MECH))
  ft <- fisher.test(matrix(c(k, length(mg) - k,
                             length(intersect(allg, MECH)) - k,
                             length(allg) - length(mg) - (length(intersect(allg, MECH)) - k)), 2),
                    alternative = "greater")
  rows[[mc]] <- data.frame(module = mc, size = length(mg), degen_cor = round(rD, 3),
                           degen_p = signif(pD, 3), mech_genes = k, mech_fisher_p = signif(ft$p.value, 3))
}
mt <- do.call(rbind, rows); mt <- mt[order(mt$degen_p), ]
write.csv(mt, file.path(RES, "R_wgcna_module_trait.csv"), row.names = FALSE)
cat("\n=== WGCNA 模块-退变 + 力学富集 ===\n"); print(mt, row.names = FALSE)

best <- mt$module[1]
bestGenes <- allg[moduleColors == best]
write.csv(data.frame(gene = bestGenes, mechano = bestGenes %in% MECH),
          file.path(RES, sprintf("R_wgcna_%s_genes.csv", best)), row.names = FALSE)
cat("\n退变最相关模块:", best, "(", length(bestGenes), "基因), 力学交集:",
    paste(intersect(bestGenes, MECH), collapse = ", "), "\n")

# 图
png(file.path(FIG, "R_wgcna_module_trait.png"), 1100, 600, res = 120)
par(mfrow = c(1, 2), mar = c(6, 5, 3, 1))
plot(sft$fitIndices$Power, -sign(sft$fitIndices$slope) * sft$fitIndices$SFT.R.sq, type = "b",
     xlab = "soft power", ylab = "scale-free R2", main = paste("软阈 (power=", power, ")")); abline(h = 0.85, col = "red", lty = 2)
barplot(mt$degen_cor, names.arg = mt$module, las = 2, col = ifelse(mt$degen_cor > 0, "firebrick", "steelblue"),
        main = "模块-退变 相关", ylab = "cor")
dev.off()
cat("\n输出: results/R_wgcna_module_trait.csv, R_wgcna_", best, "_genes.csv; figures/R_wgcna_module_trait.png\n", sep = "")
