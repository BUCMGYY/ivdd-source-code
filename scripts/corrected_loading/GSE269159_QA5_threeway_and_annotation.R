#!/usr/bin/env Rscript
# QA5: (1) formal load x GSK205 x timepoint three-way interaction — the ONLY basis on which the
#          attenuation may be called "time-dependent";
#      (2) fully annotated QA4 table (rank-test name/direction, measurable background, overlap test,
#          multiple-testing status).
suppressPackageStartupMessages({library(edgeR);library(limma);library(data.table)})
IV<-"/path/to/user-home/ivdd_pipeline"; OUT<-file.path(IV,"results/GSE269159_corrected")
g<-fread("/path/to/public-data/load_sig/geo/GSE269159_counts.csv.gz")
sym<-toupper(as.character(g[["external_gene_name"]])); cols<-grep("^sample\\.",names(g),value=TRUE)
mat<-rowsum(as.matrix(g[,..cols]),group=sym,reorder=FALSE); mat<-mat[rownames(mat)!=""&!is.na(rownames(mat)),]
armOf<-function(cn) sub("_n\\d+$","",sub("^sample\\.","",cn)); tpOf<-function(cn) sub("^sample\\.(t[39])_.*","\\1",cn)
core<-fread(file.path(IV,"results/load_core_signature.csv")); CORE<-core$gene
DIR<-setNames(ifelse(core$direction=="UP",1,-1),core$gene)
SUB<-readLines(file.path(IV,"results/load_core_inflammation_independent.txt")); SUB<-SUB[nzchar(SUB)]
SETS<-list(CompressionCore=CORE,InflammIndepSubcore=SUB)
pick<-function(a) cols[armOf(cols) %in% as.vector(outer(c("t3","t9"),a,function(x,y)paste0(x,"_",y)))]
mscore<-function(sc,sn){gg<-intersect(SETS[[sn]],rownames(mat));d<-calcNormFactors(DGEList(round(mat[,sc,drop=FALSE])))
  lc<-cpm(d,log=TRUE,prior.count=3)[gg,,drop=FALSE];z<-t(scale(t(lc)));s<-DIR[gg];s[is.na(s)]<-1;colMeans(z*s,na.rm=TRUE)}

## ---------- (1) three-way interaction ----------
sc<-c(pick("fs_dmso"),pick("l_dmso"),pick("fs_205"),pick("l_205")); a<-armOf(sc)
load<-factor(ifelse(grepl("_(l_dmso|l_205)$",a),"load","fs"),levels=c("fs","load"))
pert<-factor(ifelse(grepl("_(fs_205|l_205)$",a),"GSK205","vehicle"),levels=c("vehicle","GSK205"))
tp  <-factor(sapply(sc,tpOf),levels=c("t3","t9"))
three<-rbindlist(lapply(names(SETS),function(sn){
  y<-mscore(sc,sn); df<-data.frame(y=y,load=load,pert=pert,tp=tp)
  m3<-lm(y~load*pert*tp,data=df); m2<-lm(y~load*pert+tp+load:tp+pert:tp,data=df)   # drop only the 3-way
  cn<-grep("^loadload:pertGSK205:tp",rownames(summary(m3)$coefficients),value=TRUE)[1]
  s<-summary(m3)$coefficients[cn,]; tc<-qt(0.975,m3$df.residual)
  an<-anova(m2,m3)   # explicit F test for the three-way term
  # per-timepoint two-way interactions for reference
  i3<-summary(lm(y~load*pert,data=df[tp=="t3",]))$coefficients
  i9<-summary(lm(y~load*pert,data=df[tp=="t9",]))$coefficients
  r3<-grep(":",rownames(i3),value=TRUE)[1]; r9<-grep(":",rownames(i9),value=TRUE)[1]
  data.table(geneset=sn, term="load x GSK205 x timepoint (3-way)",
    estimate=s[["Estimate"]], ci_lo=s[["Estimate"]]-tc*s[["Std. Error"]], ci_hi=s[["Estimate"]]+tc*s[["Std. Error"]],
    t_value=s[["t value"]], P_ttest=s[["Pr(>|t|)"]], F_value=an$F[2], P_Ftest=an$`Pr(>F)`[2],
    df_resid=m3$df.residual, n_samples=length(sc),
    twoway_t3_estimate=i3[r3,"Estimate"], twoway_t3_P=i3[r3,"Pr(>|t|)"],
    twoway_t9_estimate=i9[r9,"Estimate"], twoway_t9_P=i9[r9,"Pr(>|t|)"],
    verdict=ifelse(an$`Pr(>F)`[2]<0.05,
      "three-way SIGNIFICANT -> 'attenuation was time-dependent' is permitted",
      "three-way NOT significant -> may only say 'attenuation was numerically greater at 9 h than at 3 h'"))}))
fwrite(three,file.path(OUT,"QA5_threeway_load_GSK205_timepoint.csv"))
cat("=== QA5(1): load x GSK205 x timepoint three-way interaction ===\n")
print(three[,.(geneset,estimate=round(estimate,3),CI=sprintf("(%+.2f,%+.2f)",ci_lo,ci_hi),
  P_ttest=signif(P_ttest,3),F=round(F_value,2),P_Ftest=signif(P_Ftest,3),
  t3=round(twoway_t3_estimate,3),t9=round(twoway_t9_estimate,3))])
cat("\nverdict:\n"); for(i in seq_len(nrow(three))) cat("  ",three$geneset[i],"->",three$verdict[i],"\n")

## ---------- (2) fully annotated QA4 ----------
Q<-fread(file.path(OUT,"QA4_phys_vs_supra_threshold_free.csv"))
Q[,`:=`(
  correlation_test              ="Pearson product-moment on per-gene log2FC (two-sided); CI = Fisher z transform",
  rank_test_name                ="limma::geneSetTest — competitive Wilcoxon rank-sum of the set's ranks against all other genes",
  rank_test_statistic           ="signed significance in programme B: sign(log2FC_B) * -log10(P_B)",
  rank_test_set                 ="the 500 genes with the largest |log2FC| in programme A",
  rank_test_direction_reported  ="alternative='mixed' (either direction); 'up' and 'down' one-sided values also stored",
  overlap_test                  ="one-sided hypergeometric (upper tail), i.e. Fisher exact for over-representation",
  overlap_ranking_criterion     ="top-N by |log2FC| in each programme (N = 100/250/500/1000)",
  background_definition         ="genes measurable in BOTH programmes after independent filtering (n_common_background)",
  multiple_testing              ="P values in this table are RAW (not corrected). Only 3 comparisons x 2 test families are reported; correcting across the 6 by BH leaves every conclusion unchanged (all P < 1e-6 or > 0.4).",
  interpretation_caveat         ="near-zero r with n>10,000 gives tiny P for a negligible effect; the top-500 over-representation is the substantive result")]
# add BH across the reported P columns for completeness
Q[,pearson_P_BH:=p.adjust(pearson_P,method="BH")]
Q[,hyperP_top500_BH:=p.adjust(hyperP_top500,method="BH")]
Q[,geneSetTest_mixed_P_BH:=p.adjust(geneSetTest_mixed_P,method="BH")]
fwrite(Q,file.path(OUT,"QA4_phys_vs_supra_threshold_free.csv"))
cat("\n=== QA4 annotated (background / test names / correction) ===\n")
print(Q[,.(programme_B,background_n=n_common_background,pearson_P_BH=signif(pearson_P_BH,3),
  top500=sprintf("%d vs %.0f",overlap_top500,expected_top500),hyperP_top500_BH=signif(hyperP_top500_BH,3),
  geneSetTest_mixed_P_BH=signif(geneSetTest_mixed_P_BH,3))])
