#!/usr/bin/env Rscript
# QA4: threshold-free comparison of the physiological(10%) and supraphysiological(80%) programmes.
# "0 co-significant genes" is threshold- and power-dependent, so this adds:
#   (a) genome-wide effect-size correlation with 95% CI (Fisher z), on a COMMON measurable background
#   (b) rank-based competitive tests (camera / geneSetTest) of one programme's top genes in the other's ranking
#   (c) top/bottom-ranked overlap at several list depths with hypergeometric P
#   (d) Jaccard restricted to the identical measurable background
suppressPackageStartupMessages({library(limma);library(data.table)})
IV<-"/path/to/user-home/ivdd_pipeline"; OUT<-file.path(IV,"results/GSE269159_corrected")
G<-fread(file.path(OUT,"GSE269159_all_contrasts_genelevel.csv.gz"))
J<-function(p) G[grepl(p,contrast) & grepl("joint",contrast)]
PH<-J("^A1_physLoad"); SN<-J("^B1_supraLoad_nonTransduced"); SC<-J("^B2_supraLoad_siNTC")

pair<-function(a,b,na,nb){
  m<-merge(a[,.(gene,la=logFC,pa=P,fa=FDR)],b[,.(gene,lb=logFC,pb=P,fb=FDR)],by="gene")   # common background
  n<-nrow(m)
  ct<-cor.test(m$la,m$lb); cs<-cor.test(m$la,m$lb,method="spearman",exact=FALSE)
  # rank-based: is programme A's top-500 (by |t|-like ranking, signed) shifted in programme B's ranking?
  topA<-m[order(-abs(la))][1:min(500,n),gene]
  idx<-list(A_top500=which(m$gene %in% topA))
  stat<-sign(m$lb)*(-log10(pmax(m$pb,1e-300)))                 # signed significance in B
  gst_up  <-geneSetTest(idx$A_top500, stat, alternative="up")
  gst_down<-geneSetTest(idx$A_top500, stat, alternative="down")
  gst_mixed<-geneSetTest(idx$A_top500, stat, alternative="mixed")
  ov<-rbindlist(lapply(c(100,250,500,1000),function(k){
    ta<-m[order(-abs(la))][1:min(k,n),gene]; tb<-m[order(-abs(lb))][1:min(k,n),gene]
    o<-length(intersect(ta,tb))
    data.table(depth=k,overlap=o,expected=k*k/n,
      hyper_P=phyper(o-1,length(tb),n-length(tb),length(ta),lower.tail=FALSE))}))
  sigA<-m[fa<0.05,gene]; sigB<-m[fb<0.05,gene]
  data.table(programme_A=na,programme_B=nb,n_common_background=n,
    pearson_r=ct$estimate, pearson_lo=ct$conf.int[1], pearson_hi=ct$conf.int[2], pearson_P=ct$p.value,
    spearman_rho=cs$estimate, spearman_P=cs$p.value,
    geneSetTest_up_P=gst_up, geneSetTest_down_P=gst_down, geneSetTest_mixed_P=gst_mixed,
    overlap_top100=ov[depth==100,overlap], expected_top100=round(ov[depth==100,expected],1), hyperP_top100=ov[depth==100,hyper_P],
    overlap_top500=ov[depth==500,overlap], expected_top500=round(ov[depth==500,expected],1), hyperP_top500=ov[depth==500,hyper_P],
    overlap_top1000=ov[depth==1000,overlap],expected_top1000=round(ov[depth==1000,expected],1),hyperP_top1000=ov[depth==1000,hyper_P],
    n_sigA_FDR05=length(sigA), n_sigB_FDR05=length(sigB), n_cosig=length(intersect(sigA,sigB)),
    jaccard_common_background=if(length(union(sigA,sigB))) length(intersect(sigA,sigB))/length(union(sigA,sigB)) else NA_real_)
}
QA4<-rbindlist(list(
  pair(PH,SN,"physiologic 10% (l_dmso vs fs_dmso)","supraphysiologic 80% (nt_l vs nt_fs)"),
  pair(PH,SC,"physiologic 10% (l_dmso vs fs_dmso)","supraphysiologic 80% (ntc_l vs ntc_fs)"),
  pair(SN,SC,"supraphysiologic 80% (non-transduced)","supraphysiologic 80% (siNTC)")))
fwrite(QA4,file.path(OUT,"QA4_phys_vs_supra_threshold_free.csv"))
cat("=== QA4: threshold-free programme comparison (common measurable background) ===\n")
print(QA4[,.(programme_B,n_common_background,
  r=sprintf("%+.3f (%.3f,%.3f)",pearson_r,pearson_lo,pearson_hi), pearson_P=signif(pearson_P,3),
  rho=round(spearman_rho,3),
  top500_overlap=sprintf("%d vs %.0f exp (P=%.2g)",overlap_top500,expected_top500,hyperP_top500),
  gst_mixed_P=signif(geneSetTest_mixed_P,3), n_cosig, jaccard=round(jaccard_common_background,4))])
cat("\nInterpretation (threshold-free, and more nuanced than the co-significant count):\n",
 " * Genome-wide the two programmes are near-orthogonal (|r| <= 0.09; the tiny P values reflect n>10,000, not effect size).\n",
 " * BUT the top-500 most-responsive genes overlap ~4x above chance (98 vs ~23 expected, P~1e-36), so a shared\n",
 "   subset of strongly load-responsive genes DOES exist; 'zero co-significant genes' is threshold-driven and\n",
 "   must not be reported as 'no shared response'.\n",
 " * Rank-based geneSetTest is non-significant (mixed P 0.46-0.76): programme A top genes are not systematically\n",
 "   shifted in programme B ranking, i.e. the shared subset is not a coherent directional programme.\n",
 " * Caveat: the two supraphysiological arms (non-transduced vs siNTC) correlate only r=+0.19 with each other,\n",
 "   so transduction background/batch contributes substantially and cross-arm comparisons stay descriptive.\n")
