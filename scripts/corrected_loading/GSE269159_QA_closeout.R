#!/usr/bin/env Rscript
# P0-1 close-out QA (items 1-4). emmeans is not installed -> estimated marginal means are computed
# directly from the model matrix + vcov (identical to emmeans for these balanced designs).
# The GSK205 attenuation RATIO is obtained by nonparametric bootstrap over samples — it is NOT
# read off the interaction coefficient.
suppressPackageStartupMessages({library(edgeR);library(limma);library(data.table)})
IV<-"/path/to/user-home/ivdd_pipeline"; OUT<-file.path(IV,"results/GSE269159_corrected")
set.seed(20260814); NBOOT<-4000

g<-fread("/path/to/public-data/load_sig/geo/GSE269159_counts.csv.gz")
sym<-toupper(as.character(g[["external_gene_name"]]))
cols<-grep("^sample\\.",names(g),value=TRUE)
mat<-rowsum(as.matrix(g[,..cols]),group=sym,reorder=FALSE); mat<-mat[rownames(mat)!=""&!is.na(rownames(mat)),]
armOf<-function(cn) sub("_n\\d+$","",sub("^sample\\.","",cn)); tpOf<-function(cn) sub("^sample\\.(t[39])_.*","\\1",cn)
core<-fread(file.path(IV,"results/load_core_signature.csv")); CORE<-core$gene
DIR<-setNames(ifelse(core$direction=="UP",1,-1),core$gene)
SUB<-readLines(file.path(IV,"results/load_core_inflammation_independent.txt")); SUB<-SUB[nzchar(SUB)]
SETS<-list(CompressionCore=CORE,InflammIndepSubcore=SUB)
pick<-function(arms,tps) cols[armOf(cols) %in% as.vector(outer(tps,arms,function(a,b)paste0(a,"_",b)))]

# signed module score on a given sample set
mscore<-function(sc,setname){
  gg<-intersect(SETS[[setname]],rownames(mat))
  d<-DGEList(round(mat[,sc,drop=FALSE])); d<-calcNormFactors(d)
  lc<-cpm(d,log=TRUE,prior.count=3)[gg,,drop=FALSE]; z<-t(scale(t(lc)))
  s<-DIR[gg]; s[is.na(s)]<-1
  colMeans(z*s,na.rm=TRUE)
}

## ================= QA1: EMMs + load effect ± GSK205 + bootstrapped attenuation =================
qa1<-rbindlist(lapply(names(SETS),function(sn){
 rbindlist(lapply(list(c("t3","t9"),"t3","t9"),function(TP){
  sc<-c(pick("fs_dmso",TP),pick("l_dmso",TP),pick("fs_205",TP),pick("l_205",TP))
  a<-armOf(sc)
  load<-factor(ifelse(grepl("_(l_dmso|l_205)$",a),"load","fs"),levels=c("fs","load"))
  pert<-factor(ifelse(grepl("_(fs_205|l_205)$",a),"GSK205","vehicle"),levels=c("vehicle","GSK205"))
  tp<-factor(sapply(sc,tpOf)); y<-mscore(sc,sn)
  df<-data.frame(y=y,load=load,pert=pert,tp=tp)
  m<-if(length(unique(tp))>1) lm(y~tp+load*pert,data=df) else lm(y~load*pert,data=df)
  V<-vcov(m); b<-coef(m); dfree<-m$df.residual; tc<-qt(0.975,dfree)
  # EMM = prediction at each (load,pert) averaged over timepoints (balanced -> equal weights)
  emm<-function(L,P){
    nd<-expand.grid(load=factor(L,levels=levels(load)),pert=factor(P,levels=levels(pert)),
                    tp=factor(levels(tp),levels=levels(tp)))
    X<-model.matrix(delete.response(terms(m)),nd); x<-colMeans(X)
    est<-sum(x*b); se<-sqrt(as.numeric(t(x)%*%V%*%x)); c(est,se)
  }
  E<-list(fs_veh=emm("fs","vehicle"),  l_veh=emm("load","vehicle"),
          fs_205=emm("fs","GSK205"),   l_205=emm("load","GSK205"))
  # load effect within each drug condition (linear contrast -> exact SE)
  lc_eff<-function(P){
    nd1<-expand.grid(load=factor("load",levels=levels(load)),pert=factor(P,levels=levels(pert)),tp=factor(levels(tp),levels=levels(tp)))
    nd0<-expand.grid(load=factor("fs"  ,levels=levels(load)),pert=factor(P,levels=levels(pert)),tp=factor(levels(tp),levels=levels(tp)))
    x<-colMeans(model.matrix(delete.response(terms(m)),nd1))-colMeans(model.matrix(delete.response(terms(m)),nd0))
    est<-sum(x*b); se<-sqrt(as.numeric(t(x)%*%V%*%x)); p<-2*pt(abs(est/se),dfree,lower.tail=FALSE)
    c(est,se,p)
  }
  Lv<-lc_eff("vehicle"); Lg<-lc_eff("GSK205")
  # bootstrap the attenuation ratio 1 - (load effect under GSK205)/(load effect under vehicle)
  boots<-replicate(NBOOT,{
    idx<-unlist(lapply(split(seq_along(y),paste(load,pert,tp)),function(i) sample(i,length(i),replace=TRUE)))
    d2<-df[idx,]
    mb<-try(if(length(unique(d2$tp))>1) lm(y~tp+load*pert,data=d2) else lm(y~load*pert,data=d2),silent=TRUE)
    if(inherits(mb,"try-error")) return(NA_real_)
    bb<-coef(mb)
    ev<-bb[["loadload"]]; ig<-grep(":",names(bb),value=TRUE)[1]
    eg<-ev+ifelse(is.na(ig),0,bb[[ig]])
    if(!is.finite(ev)||abs(ev)<1e-8) return(NA_real_)
    1-eg/ev })
  boots<-boots[is.finite(boots)]
  data.table(geneset=sn, timepoints=paste(TP,collapse="+"),
    EMM_fs_vehicle=E$fs_veh[1], EMM_fs_vehicle_SE=E$fs_veh[2],
    EMM_load_vehicle=E$l_veh[1], EMM_load_vehicle_SE=E$l_veh[2],
    EMM_fs_GSK205=E$fs_205[1], EMM_fs_GSK205_SE=E$fs_205[2],
    EMM_load_GSK205=E$l_205[1], EMM_load_GSK205_SE=E$l_205[2],
    loadEffect_vehicle=Lv[1], loadEffect_vehicle_lo=Lv[1]-tc*Lv[2], loadEffect_vehicle_hi=Lv[1]+tc*Lv[2], loadEffect_vehicle_P=Lv[3],
    loadEffect_GSK205 =Lg[1], loadEffect_GSK205_lo =Lg[1]-tc*Lg[2], loadEffect_GSK205_hi =Lg[1]+tc*Lg[2], loadEffect_GSK205_P =Lg[3],
    attenuation_ratio_point=1-Lg[1]/Lv[1],
    attenuation_ratio_boot_median=median(boots), attenuation_ratio_boot_lo=quantile(boots,.025),
    attenuation_ratio_boot_hi=quantile(boots,.975), n_boot_used=length(boots),
    attenuation_method="nonparametric bootstrap over samples (stratified by cell), 4000 resamples")
 }))}))
fwrite(qa1,file.path(OUT,"QA1_GSK205_EMM_and_attenuation.csv"))
cat("=== QA1: load effect with/without GSK205 + bootstrapped attenuation ===\n")
print(qa1[,.(geneset,timepoints,loadEffect_vehicle=round(loadEffect_vehicle,3),
  vehCI=sprintf("(%.2f,%.2f)",loadEffect_vehicle_lo,loadEffect_vehicle_hi),
  loadEffect_GSK205=round(loadEffect_GSK205,3),
  gskCI=sprintf("(%.2f,%.2f)",loadEffect_GSK205_lo,loadEffect_GSK205_hi),
  atten=sprintf("%.0f%% (%.0f%%,%.0f%%)",100*attenuation_ratio_boot_median,
                100*attenuation_ratio_boot_lo,100*attenuation_ratio_boot_hi))])

## ================= QA2: the three interactions at t3, t9 and joint =================
inter<-function(ctrlFS,ctrlL,pertFS,pertL,label,TP){
  sc<-c(pick(ctrlFS,TP),pick(ctrlL,TP),pick(pertFS,TP),pick(pertL,TP)); a<-armOf(sc)
  load<-factor(ifelse(grepl(paste0("_(",ctrlL,"|",pertL,")$"),a),"load","fs"),levels=c("fs","load"))
  pert<-factor(ifelse(grepl(paste0("_(",pertFS,"|",pertL,")$"),a),"pert","ctrl"),levels=c("ctrl","pert"))
  tp<-factor(sapply(sc,tpOf))
  rbindlist(lapply(names(SETS),function(sn){
    y<-mscore(sc,sn); df<-data.frame(y=y,load=load,pert=pert,tp=tp)
    m<-if(length(unique(tp))>1) lm(y~tp+load*pert,data=df) else lm(y~load*pert,data=df)
    cn<-grep(":",rownames(summary(m)$coefficients),value=TRUE)[1]
    s<-summary(m)$coefficients[cn,]; tc<-qt(0.975,m$df.residual)
    data.table(interaction_term=label,geneset=sn,timepoints=paste(TP,collapse="+"),
      estimate=s[["Estimate"]],ci_lo=s[["Estimate"]]-tc*s[["Std. Error"]],
      ci_hi=s[["Estimate"]]+tc*s[["Std. Error"]],P=s[["Pr(>|t|)"]],df=m$df.residual,n_samples=length(sc))}))
}
qa2<-rbindlist(lapply(list(c("t3","t9"),"t3","t9"),function(TP) rbindlist(list(
  inter("fs_dmso","l_dmso","fs_205","l_205","load x GSK205 (physiologic 10%)",TP),
  inter("ntc_fs","ntc_l","piezo1_fs","piezo1_l","load x siPIEZO1 (supraphysiologic 80%)",TP),
  inter("ntc_fs","ntc_y","piezo1_fs","piezo1_y","Yoda1 x siPIEZO1",TP)))))
qa2[,FDR:=p.adjust(P,method="BH")]
fwrite(qa2,file.path(OUT,"QA2_interactions_by_timepoint.csv"))
cat("\n=== QA2: interactions at t3 / t9 / joint (is any conclusion driven by one timepoint?) ===\n")
print(qa2[geneset=="CompressionCore",.(interaction_term,timepoints,estimate=round(estimate,3),
  CI=sprintf("(%+.2f,%+.2f)",ci_lo,ci_hi),P=signif(P,3),FDR=signif(FDR,3))])

## ================= QA3: PIEZO1 knockdown efficiency =================
d<-DGEList(round(mat)); d<-calcNormFactors(d); LC<-cpm(d,log=TRUE,prior.count=3)
kd<-rbindlist(lapply(c("fs","l","y"),function(cond) rbindlist(lapply(c("t3","t9"),function(tp){
  ntc<-pick(paste0("ntc_",cond),tp); pz<-pick(paste0("piezo1_",cond),tp); nt<-pick(paste0("nt_",cond),tp)
  rbindlist(lapply(c("PIEZO1","TRPV4"),function(gene){
    if(!gene %in% rownames(LC)) return(NULL)
    a<-LC[gene,pz]; b<-LC[gene,ntc]; tt<-t.test(a,b)
    data.table(gene=gene,timepoint=tp,
      condition=c(fs="free swelling",l="supraphysiologic 80% load",y="Yoda1")[[cond]],
      mean_log2CPM_nonTransduced=if(length(nt)) mean(LC[gene,nt]) else NA_real_,
      mean_log2CPM_siNTC=mean(b), mean_log2CPM_siPIEZO1=mean(a),
      log2FC_siPIEZO1_vs_siNTC=mean(a)-mean(b),
      pct_knockdown=100*(1-2^(mean(a)-mean(b))),
      P=tt$p.value, ci_lo=tt$conf.int[1], ci_hi=tt$conf.int[2])}))}))))
fwrite(kd,file.path(OUT,"QA3_PIEZO1_knockdown_efficiency.csv"))
cat("\n=== QA3: PIEZO1 knockdown efficiency (siPIEZO1 vs siNTC) ===\n")
print(kd[gene=="PIEZO1",.(timepoint,condition,log2FC=round(log2FC_siPIEZO1_vs_siNTC,3),
  pct_knockdown=round(pct_knockdown,1),P=signif(P,3))])
cat("\n(TRPV4 shown as a specificity control)\n")
print(kd[gene=="TRPV4",.(timepoint,condition,log2FC=round(log2FC_siPIEZO1_vs_siNTC,3),P=signif(P,3))])
