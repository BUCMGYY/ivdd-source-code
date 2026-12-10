#!/usr/bin/env Rscript
# Tier 3 — attribute the FROZEN compression core to channels (TRPV4 GSK101/GSK205, PIEZO1 Yoda1/siPIEZO1)
# and separate inflammation (IL-1). GSE269159 porcine chondrocyte, +timepoint covariate. Different
# CONTRASTS than the load-vs-fs that defined the core (agonist/antagonist/KD/IL-1) -> not circular.
suppressPackageStartupMessages({library(edgeR);library(limma);library(data.table)})
RES<-"/path/to/user-home/ivdd_pipeline/results"; F<-0.05; L<-0.585
g<-fread("/path/to/public-data/load_sig/geo/GSE269159_counts.csv.gz")
sym<-toupper(as.character(g[["external_gene_name"]]))
allcols<-grep("^sample\\.",names(g),value=TRUE)
mat<-rowsum(as.matrix(g[,..allcols]),group=sym,reorder=FALSE); mat<-mat[rownames(mat)!=""&!is.na(rownames(mat)),]
arm<-function(col) sub("_n[0-9]+$","",sub("^sample\\.t[39]_","",col))
tpv<-function(col) sub("^sample\\.(t[39])_.*","\\1",col)
# generic 2-group limma-voom with timepoint covariate; returns df(gene,lfc,fdr)
contrast_de<-function(colsA,colsB){
  cols<-c(colsA,colsB)
  grp<-factor(c(rep("A",length(colsA)),rep("B",length(colsB))),levels=c("B","A"))
  tp<-factor(sapply(cols,tpv))
  d<-DGEList(round(mat[,cols,drop=FALSE])); k<-filterByExpr(d,group=grp); d<-d[k,,keep.lib.sizes=FALSE]; d<-calcNormFactors(d)
  des<-if(length(unique(tp))>1) model.matrix(~tp+grp) else model.matrix(~grp)
  v<-voom(d,des); fit<-eBayes(lmFit(v,des)); co<-tail(colnames(des),1)
  tt<-topTable(fit,coef=co,number=Inf,sort.by="none")
  data.frame(gene=rownames(tt),lfc=tt$logFC,fdr=tt$adj.P.Val)
}
# 2x2 interaction: does the load(l-vs-fs) effect differ by perturbation? returns interaction lfc+fdr.
# fs_ctrl/l_ctrl (cond*ctrl) vs fs_pert/l_pert. Interaction<0 rel. to load = load response attenuated.
interaction_de<-function(fs_ctrl,l_ctrl,fs_pert,l_pert){
  cols<-c(fs_ctrl,l_ctrl,fs_pert,l_pert)
  cond<-factor(c(rep("fs",length(fs_ctrl)),rep("l",length(l_ctrl)),rep("fs",length(fs_pert)),rep("l",length(l_pert))),levels=c("fs","l"))
  pert<-factor(c(rep("ctrl",length(fs_ctrl)+length(l_ctrl)),rep("pert",length(fs_pert)+length(l_pert))),levels=c("ctrl","pert"))
  tp<-factor(sapply(cols,tpv))
  d<-DGEList(round(mat[,cols,drop=FALSE])); k<-filterByExpr(d,group=cond); d<-d[k,,keep.lib.sizes=FALSE]; d<-calcNormFactors(d)
  des<-if(length(unique(tp))>1) model.matrix(~tp+cond*pert) else model.matrix(~cond*pert)
  ic<-grep(":",colnames(des),value=TRUE)[1]
  v<-voom(d,des); fit<-eBayes(lmFit(v,des)); tt<-topTable(fit,coef=ic,number=Inf,sort.by="none")
  data.frame(gene=rownames(tt),lfc=tt$logFC,fdr=tt$adj.P.Val)
}
pick<-function(a) allcols[sapply(allcols,arm)==a]
# --- contrasts ---
C_load    <- contrast_de(pick("l_dmso"),  pick("fs_dmso"))                 # reference load response
C_trpv4ag <- contrast_de(pick("101_dmso"),pick("fs_dmso"))                 # GSK101 TRPV4 agonist
C_load205 <- contrast_de(pick("l_205"),   pick("fs_205"))                  # load response with TRPV4 blocked
C_pz_ag   <- contrast_de(pick("ntc_y"),   pick("ntc_fs"))                  # Yoda1 PIEZO1 agonist (ctrl siRNA)
C_load_ntc<- contrast_de(pick("ntc_l"),   pick("ntc_fs"))                  # load response, ctrl siRNA
C_load_kd <- contrast_de(pick("piezo1_l"),pick("piezo1_fs"))              # load response, PIEZO1 knockdown
C_il1     <- contrast_de(pick("il_dmso"), pick("fs_dmso"))                 # IL-1 program
# formal 2x2 interaction blockade tests (positive evidence of channel-dependence)
I_trpv4   <- interaction_de(pick("fs_dmso"),pick("l_dmso"),pick("fs_205"),pick("l_205"))     # GSK205 blocks load?
I_piezo1  <- interaction_de(pick("ntc_fs"),pick("ntc_l"),pick("piezo1_fs"),pick("piezo1_l")) # siPIEZO1 blocks load?
cat(sprintf("contrasts genes: load=%d trpv4ag=%d pz_ag=%d il1=%d | interaction: trpv4=%d piezo1=%d\n",
  nrow(C_load),nrow(C_trpv4ag),nrow(C_pz_ag),nrow(C_il1),nrow(I_trpv4),nrow(I_piezo1)))

core<-fread(sprintf("%s/load_core_signature.csv",RES))
get<-function(df,gn,col) df[[col]][match(gn,df$gene)]
K<-data.frame(gene=core$gene, load_dir=core$direction,
  loadlfc=get(C_load,core$gene,"lfc"), loadfdr=get(C_load,core$gene,"fdr"),
  trpv4ag_lfc=get(C_trpv4ag,core$gene,"lfc"), trpv4ag_fdr=get(C_trpv4ag,core$gene,"fdr"),
  trpv4block_lfc=get(I_trpv4,core$gene,"lfc"), trpv4block_fdr=get(I_trpv4,core$gene,"fdr"),
  pz_ag_lfc=get(C_pz_ag,core$gene,"lfc"), pz_ag_fdr=get(C_pz_ag,core$gene,"fdr"),
  piezo1block_lfc=get(I_piezo1,core$gene,"lfc"), piezo1block_fdr=get(I_piezo1,core$gene,"fdr"),
  il1_lfc=get(C_il1,core$gene,"lfc"), il1_fdr=get(C_il1,core$gene,"fdr"))
ld<-ifelse(K$load_dir=="UP",1,-1)
sig<-function(l,f) !is.na(f)&f<F&abs(l)>=L
# POSITIVE evidence only. mimic: agonist moves gene same direction as load. block: interaction significant
# AND attenuating (opposite sign to load direction = load response reduced by antagonist/KD).
K$trpv4_mimic <- sig(K$trpv4ag_lfc,K$trpv4ag_fdr)&sign(K$trpv4ag_lfc)==ld
K$trpv4_block <- !is.na(K$trpv4block_fdr)&K$trpv4block_fdr<F&sign(K$trpv4block_lfc)==-ld
K$piezo1_mimic<- sig(K$pz_ag_lfc,K$pz_ag_fdr)&sign(K$pz_ag_lfc)==ld
K$piezo1_block<- !is.na(K$piezo1block_fdr)&K$piezo1block_fdr<F&sign(K$piezo1block_lfc)==-ld
K$trpv4 <- K$trpv4_mimic | K$trpv4_block
K$piezo1<- K$piezo1_mimic| K$piezo1_block
K$attribution<-with(K,ifelse(trpv4&piezo1,"shared",ifelse(trpv4,"TRPV4",ifelse(piezo1,"PIEZO1","unattributed"))))
# IL-1 overlap: moved by IL-1 same direction as load
K$il1_overlap<- sig(K$il1_lfc,K$il1_fdr)&sign(K$il1_lfc)==ld
fwrite(K,sprintf("%s/load_core_channel_modules.csv",RES))
subcore<-K$gene[!K$il1_overlap]  # inflammation-independent sub-core
writeLines(subcore, sprintf("%s/load_core_inflammation_independent.txt",RES))

cat(sprintf("\n=== CHANNEL ATTRIBUTION (n=%d core) ===\n",nrow(K)))
print(table(K$attribution))
cat(sprintf("\n=== IL-1 OVERLAP: %d/%d core genes (%.0f%%) also moved by IL-1 ===\n",
  sum(K$il1_overlap),nrow(K),100*mean(K$il1_overlap)))
cat("  IL-1-overlapping:",paste(K$gene[K$il1_overlap],collapse=", "),"\n")
cat(sprintf("  inflammation-INDEPENDENT sub-core (%d):",length(subcore)),paste(subcore,collapse=", "),"\n")
# inflammation md
con<-file(sprintf("%s/load_core_inflammation.md",RES),"w")
writeLines(c("# Tier 3 — channel attribution + IL-1 separation of the frozen compression core","",
  sprintf("GSE269159 porcine chondrocyte (n=4/arm, t3/t9 covariate). Attribution uses agonist/antagonist/KD/IL-1 contrasts — different from the load-vs-fs that defined the core (not circular)."),"",
  "## Channel attribution", paste(capture.output(print(table(K$attribution))),collapse="\n"),"",
  sprintf("## IL-1 overlap: %d/%d core genes (%.0f%%) are also IL-1-inducible",sum(K$il1_overlap),nrow(K),100*mean(K$il1_overlap)),
  sprintf("IL-1-overlapping: %s",paste(K$gene[K$il1_overlap],collapse=", ")),
  sprintf("Inflammation-independent sub-core (%d genes): %s",length(subcore),paste(subcore,collapse=", ")),"",
  "This quantifies how much of the compression core is confounded with inflammation — carried into the Tier-4 head-to-head as a separate sub-core."),con)
close(con)
cat("wrote load_core_channel_modules.csv, load_core_inflammation.md, load_core_inflammation_independent.txt\n")
