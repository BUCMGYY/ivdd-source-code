suppressPackageStartupMessages({library(edgeR);library(limma);library(data.table)})
RES<-"/path/to/user-home/ivdd_pipeline/results"; SUP_FDR<-0.05; SUP_LFC<-0.585
# --- GSE269159 compression: l_dmso vs fs_dmso, +timepoint covariate (porcine chondrocyte) ---
g<-fread("/path/to/public-data/load_sig/geo/GSE269159_counts.csv.gz")
symcol<-"external_gene_name"; sym<-toupper(as.character(g[[symcol]]))
cols<-grep("_(l|fs)_dmso_n",names(g),value=TRUE)
cnt<-as.matrix(g[,..cols]); rownames(cnt)<-make.unique(sym)  # temp
# aggregate by symbol
agg<-rowsum(cnt, group=sym, reorder=FALSE); agg<-agg[rownames(agg)!="" & !is.na(rownames(agg)),]
cond<-factor(ifelse(grepl("_l_dmso",cols),"load","fs"),levels=c("fs","load"))
tp<-factor(sub("_.*","",sub("sample\\.","",cols)))  # t3/t9
d<-DGEList(round(agg)); k<-filterByExpr(d,group=cond); d<-d[k,,keep.lib.sizes=FALSE]; d<-calcNormFactors(d)
des<-model.matrix(~tp+cond); v<-voom(d,des); fit<-eBayes(lmFit(v,des))
tt<-topTable(fit,coef="condload",number=Inf,sort.by="none")
gse<-data.frame(gene=rownames(tt), lfc_gse269159=tt$logFC, fdr_gse269159=tt$adj.P.Val)
cat(sprintf("GSE269159 compression: %d genes, FDR<.05=%d\n",nrow(gse),sum(gse$fdr_gse269159<0.05)))

# --- rat_compression + rat_strain from diagnostic ---
M<-fread(sprintf("%s/load_core_ALLmodality_diagnostic.csv",RES))
D<-merge(M[,.(gene,lfc_rat_compression,fdr_rat_compression,lfc_rat_strain,fdr_rat_strain)], gse, by="gene")
sup_rc<-with(D,!is.na(fdr_rat_compression)&fdr_rat_compression<SUP_FDR&abs(lfc_rat_compression)>=SUP_LFC)
sup_g <-with(D,!is.na(fdr_gse269159)&fdr_gse269159<SUP_FDR&abs(lfc_gse269159)>=SUP_LFC)
concord<-sup_rc&sup_g&(sign(D$lfc_rat_compression)==sign(D$lfc_gse269159))
core<-D[concord,]
core$direction<-ifelse(core$lfc_rat_compression>0,"UP","DOWN")
# modality opposition vs tension
core$tension_opposed<-with(core,!is.na(fdr_rat_strain)&fdr_rat_strain<SUP_FDR&abs(lfc_rat_strain)>=SUP_LFC&(sign(lfc_rat_strain)!=sign(lfc_rat_compression)))
fwrite(core[order(-abs(core$lfc_rat_compression)),], sprintf("%s/load_core_signature.csv",RES))
cat(sprintf("\n=== FROZEN COMPRESSION CORE = %d genes (UP %d / DOWN %d) ===\n",nrow(core),sum(core$direction=="UP"),sum(core$direction=="DOWN")))
cat(sprintf("  tension-opposed among core: %d (%.0f%%) -> modality-opposition finding\n",sum(core$tension_opposed),100*mean(core$tension_opposed)))
mech<-c("PIEZO1","PIEZO2","TRPV4","ANKRD1","ATF3","FOS","THBS1","CTGF","CCN2","MMP3","ACAN","ADAMTS5","EGR1","JUNB","TAGLN")
cat("  canonical mechano-genes in core:", paste(intersect(mech,core$gene),collapse=", "),"\n")
cat("  top core (by |compression lfc|):", paste(head(core$gene,25),collapse=", "),"\n")
cat("wrote FROZEN results/load_core_signature.csv\n")
