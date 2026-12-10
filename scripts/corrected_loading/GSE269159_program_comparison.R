#!/usr/bin/env Rscript
# Physiological(10%) vs supraphysiological(80%) programme comparison, IL-1 overlap (corrected),
# and GSE216445 re-analysis at the FROZEN gene-set level.
# Cross-regime comparison is done ONLY as: effect vs each arm's own matched control, genome-wide
# direction correlation, and gene-set overlap — never a naive cross-block group test.
suppressPackageStartupMessages({library(edgeR);library(limma);library(data.table)})
IV<-"/path/to/user-home/ivdd_pipeline"; OUT<-file.path(IV,"results/GSE269159_corrected")
G<-fread(file.path(OUT,"GSE269159_all_contrasts_genelevel.csv.gz"))
core<-fread(file.path(IV,"results/load_core_signature.csv")); CORE<-core$gene
DIR<-setNames(ifelse(core$direction=="UP",1,-1),core$gene)
SUB<-readLines(file.path(IV,"results/load_core_inflammation_independent.txt")); SUB<-SUB[nzchar(SUB)]
J<-function(pat) G[grepl(pat,contrast) & grepl("joint",contrast)]

phys <- J("^A1_physLoad_vs_freeSwelling")
supraNT<- J("^B1_supraLoad_nonTransduced"); supraNTC<-J("^B2_supraLoad_siNTC")
il1  <- J("^C1_IL1_vs_freeSwelling")
gsk101<-J("^A2_GSK101"); yoda<-J("^B6_Yoda1_nonTransduced")

## ---- genome-wide programme comparison ----
cmp_pair<-function(a,b,na,nb){
  m<-merge(a[,.(gene,lfc_a=logFC,fdr_a=FDR)], b[,.(gene,lfc_b=logFC,fdr_b=FDR)], by="gene")
  sig<-m[fdr_a<0.05 & fdr_b<0.05]
  data.table(programme_A=na, programme_B=nb, n_genes_common=nrow(m),
    pearson_r=cor(m$lfc_a,m$lfc_b), spearman_rho=cor(m$lfc_a,m$lfc_b,method="spearman"),
    n_sig_both=nrow(sig), pct_same_direction_among_cosig=if(nrow(sig)) 100*mean(sign(sig$lfc_a)==sign(sig$lfc_b)) else NA_real_,
    n_sigA=nrow(m[fdr_a<0.05]), n_sigB=nrow(m[fdr_b<0.05]),
    jaccard_sig=if(nrow(m[fdr_a<0.05])+nrow(m[fdr_b<0.05])>0)
      nrow(sig)/length(union(m[fdr_a<0.05,gene], m[fdr_b<0.05,gene])) else NA_real_)
}
CMP<-rbindlist(list(
  cmp_pair(phys,supraNT ,"physiologic_10pct (l_dmso vs fs_dmso)","supraphysiologic_80pct (nt_l vs nt_fs)"),
  cmp_pair(phys,supraNTC,"physiologic_10pct (l_dmso vs fs_dmso)","supraphysiologic_80pct (ntc_l vs ntc_fs)"),
  cmp_pair(phys,il1     ,"physiologic_10pct","IL-1"),
  cmp_pair(supraNT,il1  ,"supraphysiologic_80pct (nt)","IL-1"),
  cmp_pair(phys,gsk101  ,"physiologic_10pct","GSK101 agonist"),
  cmp_pair(supraNT,yoda ,"supraphysiologic_80pct (nt)","Yoda1")))
# frozen-core behaviour in each programme
core_beh<-function(x,nm){
  s<-x[gene %in% CORE]; s[,conc:=sign(logFC)==DIR[gene]]
  data.table(programme=nm, core_n=nrow(s), core_pct_concordant=100*mean(s$conc),
             core_n_FDR05=sum(s$FDR<0.05), core_mean_logFC_signed=mean(s$logFC*DIR[s$gene]),
             subcore_n_FDR05=sum(s[gene %in% SUB]$FDR<0.05),
             subcore_mean_logFC_signed=mean(s[gene %in% SUB]$logFC*DIR[s[gene %in% SUB]$gene]))
}
CB<-rbindlist(list(core_beh(phys,"physiologic_10pct"),core_beh(supraNT,"supraphysiologic_80pct_nt"),
                   core_beh(supraNTC,"supraphysiologic_80pct_siNTC"),core_beh(il1,"IL-1"),
                   core_beh(gsk101,"GSK101_agonist"),core_beh(yoda,"Yoda1")))
fwrite(CMP,file.path(OUT,"GSE269159_phys_supra_program_comparison.csv"))
fwrite(CB ,file.path(OUT,"GSE269159_phys_supra_core_behaviour.csv"))
cat("=== programme comparison ===\n"); print(CMP); cat("\n=== frozen-core behaviour per programme ===\n"); print(CB)

## ---- IL-1 overlap, corrected (per-gene, all three programmes) ----
mk<-function(x,p) x[gene %in% CORE, .(gene, lfc=logFC, fdr=FDR)][, setNames(.SD,c("gene",paste0("lfc_",p),paste0("fdr_",p)))]
OV<-Reduce(function(a,b) merge(a,b,by="gene",all=TRUE),
     list(mk(phys,"phys"),mk(supraNT,"supra"),mk(il1,"il1"),mk(gsk101,"gsk101")))
OV[,frozen_direction:=ifelse(DIR[gene]>0,"UP","DOWN")]
sig<-function(l,f) !is.na(f)&f<0.05&abs(l)>=0.585
OV[,`:=`(moved_by_physLoad = sig(lfc_phys,fdr_phys),
         moved_by_supraLoad= sig(lfc_supra,fdr_supra),
         moved_by_IL1      = sig(lfc_il1,fdr_il1),
         moved_by_GSK101   = sig(lfc_gsk101,fdr_gsk101))]
OV[,IL1_same_direction_as_load := moved_by_IL1 & (sign(lfc_il1)==DIR[gene])]
OV[,inflammation_independent_frozen := gene %in% SUB]
fwrite(OV,file.path(OUT,"GSE269159_IL1_overlap_corrected.csv"))
cat(sprintf("\n=== IL-1 overlap (corrected): %d/%d core genes moved by IL-1 in the load direction; frozen subcore n=%d, of which moved by IL-1 = %d ===\n",
  sum(OV$IL1_same_direction_as_load), nrow(OV), length(SUB), sum(OV[inflammation_independent_frozen==TRUE]$IL1_same_direction_as_load)))

## ---- GSE216445: stretch-only, Lv-Ctrl vs Piezo1-shRNA ----
t<-fread("/path/to/public-data/load_sig/geo/GSE216445_TPM.txt.gz")
t[,sym:=toupper(as.character(gene_name))]
ctrl<-paste0("A2_",1:4); kd<-paste0("A3_",1:4)
ex<-t[,lapply(.SD,mean),by=sym,.SDcols=c(ctrl,kd)]
M<-as.matrix(ex[,-1]); rownames(M)<-ex$sym; lg<-log2(M+1)
grp<-factor(c(rep("Lv_Ctrl",4),rep("Lv_Piezo1_shRNA",4)),levels=c("Lv_Ctrl","Lv_Piezo1_shRNA"))
des<-model.matrix(~grp); fit<-eBayes(lmFit(lg,des))
tt<-topTable(fit,coef=2,number=Inf,sort.by="none")
DE<-data.table(gene=rownames(tt),logFC_KD_vs_Ctrl=tt$logFC,P=tt$P.Value,FDR=tt$adj.P.Val)
# gene-set level: signed module score + camera-style competitive test
setres<-rbindlist(lapply(list(CompressionCore=CORE,InflammIndepSubcore=SUB), function(gs){
  gg<-intersect(gs,rownames(lg)); z<-t(scale(t(lg[gg,,drop=FALSE]))); s<-DIR[gg]; s[is.na(s)]<-1
  sc<-colMeans(z*s,na.rm=TRUE); m<-lm(sc~grp)
  cf<-tail(rownames(summary(m)$coefficients),1)
  est<-summary(m)$coefficients[cf,"Estimate"]; se<-summary(m)$coefficients[cf,"Std. Error"]
  p<-summary(m)$coefficients[cf,"Pr(>|t|)"]; tc<-qt(0.975,m$df.residual)
  idx<-list(set=which(rownames(lg) %in% gg)); cam<-camera(lg,idx,des,contrast=2)
  data.table(n_genes=length(gg), module_effect_KD_vs_Ctrl=est, ci_lo=est-tc*se, ci_hi=est+tc*se,
             module_P=p, camera_P=cam$PValue, camera_direction=cam$Direction)}),idcol="geneset")
# per-gene: CHANGED by KD vs "rescued toward the unloaded/expected direction"
cg<-DE[gene %in% CORE][, `:=`(frozen_direction=ifelse(DIR[gene]>0,"UP","DOWN"),
        changed_by_PIEZO1_KD = FDR<0.05 & abs(logFC_KD_vs_Ctrl)>=0.585)]
cg[, moved_opposite_to_frozen_direction := changed_by_PIEZO1_KD & (sign(logFC_KD_vs_Ctrl) != DIR[gene])]
cg[, interpretation := fifelse(!changed_by_PIEZO1_KD,"not changed by PIEZO1 knockdown",
      fifelse(moved_opposite_to_frozen_direction,
        "changed AND moved opposite to the frozen load direction (consistent with PIEZO1-dependent maintenance under stretch)",
        "changed but moved FURTHER in the frozen load direction (NOT a rescue)"))]
fwrite(setres,file.path(OUT,"GSE216445_geneset_effects.csv"))
fwrite(cg   ,file.path(OUT,"GSE216445_core_genes_changed_vs_rescued.csv"))
cat("\n=== GSE216445 (stretch-only; NO unloaded arm) gene-set effects ===\n"); print(setres)
cat(sprintf("\ncore genes changed by PIEZO1-KD: %d/%d; of these moved OPPOSITE to frozen direction (rescue-consistent): %d; moved FURTHER (not rescue): %d\n",
  sum(cg$changed_by_PIEZO1_KD), nrow(cg), sum(cg$moved_opposite_to_frozen_direction),
  sum(cg$changed_by_PIEZO1_KD & !cg$moved_opposite_to_frozen_direction)))
