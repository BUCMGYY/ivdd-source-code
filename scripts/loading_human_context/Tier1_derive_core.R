#!/usr/bin/env Rscript
# Tier 1 — derive the consensus load-response core (per frozen load_signature_PLAN.md).
# salmon NumReads -> gene(symbol) counts -> edgeR/limma-voom DE per dataset; GSE175710 (normalized) via
# limma direct; map to human by upper-cased symbol; CONSENSUS = concordant+supported in >=3/4 datasets.
# Bovine-overload and mouse (ZT-unconfirmed) contributions reported WITH and WITHOUT. No degeneration here.
suppressPackageStartupMessages({library(edgeR); library(limma); library(data.table)})
LS<-"/path/to/public-data/load_sig"; RES<-"/path/to/user-home/ivdd_pipeline/results"
SUP_FDR<-0.05; SUP_LFC<-0.585

tx2sym<-function(sp){ d<-fread(sprintf("%s/ref/%s.tx2gene.tsv",LS,sp),header=FALSE); setNames(toupper(d$V3), d$V1) }
# aggregate salmon NumReads to HUMAN symbol for a set of runs
salmon_counts<-function(sp, runs){
  t2s<-tx2sym(sp); mats<-list()
  for(r in runs){ q<-fread(sprintf("%s/quant/%s/%s/quant.sf",LS,sp,r))
    sym<-t2s[q$Name]; ok<-!is.na(sym)&sym!=""
    a<-tapply(q$NumReads[ok], sym[ok], sum); mats[[r]]<-a }
  genes<-sort(unique(unlist(lapply(mats,names))))
  m<-sapply(mats,function(a){v<-a[genes];v[is.na(v)]<-0;v}); rownames(m)<-genes
  round(m)
}
de_voom<-function(counts, grp, covar=NULL){
  d<-DGEList(counts); keep<-filterByExpr(d,group=grp); d<-d[keep,,keep.lib.sizes=FALSE]; d<-calcNormFactors(d)
  design<-if(is.null(covar)) model.matrix(~grp) else model.matrix(~covar+grp)
  v<-voom(d,design); fit<-eBayes(lmFit(v,design))
  tt<-topTable(fit,coef=ncol(design),number=Inf,sort.by="none")
  data.frame(gene=rownames(tt), log2FC=tt$logFC, adjP=tt$adj.P.Val)
}

## --- Dataset 1: rat compression (salmon) ---
s1<-fread(sprintf("%s/meta/rat_samples.csv",LS)); c1<-salmon_counts("rat",s1$run)
g1<-factor(s1$condition[match(colnames(c1),s1$run)],levels=c("control","compression"))
d1<-de_voom(c1,g1); message("rat: ",nrow(d1)," genes")

## --- Dataset 2: bovine overload vs physiological (salmon), +compartment covariate ---
s2<-fread(sprintf("%s/meta/cow_samples.csv",LS)); c2<-salmon_counts("cow",s2$run)
i2<-match(colnames(c2),s2$run); g2<-factor(s2$condition[i2],levels=c("physiological","overload")); comp<-factor(s2$tissue[i2])
d2<-de_voom(c2,g2,covar=comp); message("cow: ",nrow(d2)," genes")

## --- Dataset 3: rat cyclic strain (GSE175710, deposited NORMALIZED values) via limma direct ---
f3<-list.files(sprintf("%s/geo/gse175710",LS),full.names=TRUE)
m3list<-list()
for(f in f3){ x<-fread(f,fill=TRUE); nm<-sub(".*Sample_","",sub("\\.txt\\.gz","",basename(f)))
  sym<-toupper(as.character(x[[1]])); val<-suppressWarnings(as.numeric(x[[2]]))
  ok<-!is.na(sym)&sym!=""&!is.na(val)
  m3list[[nm]]<-tapply(val[ok], sym[ok], mean) }        # aggregate dup symbols (Excel date genes etc.)
genes3<-sort(unique(unlist(lapply(m3list,names))))
m3<-sapply(m3list,function(a){v<-a[genes3];v}); rownames(m3)<-genes3
m3<-m3[rowSums(is.na(m3))==0 & rowSums(m3)>0,,drop=FALSE]; lm3<-log2(as.matrix(m3)+0.5)
g3<-factor(ifelse(grepl("^con",colnames(m3)),"control","strain"),levels=c("control","strain"))
fit3<-eBayes(lmFit(lm3,model.matrix(~g3))); tt3<-topTable(fit3,coef=2,number=Inf,sort.by="none")
d3<-data.frame(gene=rownames(tt3),log2FC=tt3$logFC,adjP=tt3$adj.P.Val); message("rat-strain: ",nrow(d3)," genes")

## --- Dataset 4: mouse IVD exercise vs sedentary (salmon; ZT-unconfirmed, SUPPORTING) ---
s4<-fread(sprintf("%s/meta/mouse_samples.csv",LS)); c4<-salmon_counts("mouse",s4$run)
g4<-factor(s4$condition[match(colnames(c4),s4$run)],levels=c("sedentary","exercise"))
d4<-de_voom(c4,g4); message("mouse: ",nrow(d4)," genes")

## --- merge on human symbol, compute consensus ---
dss<-list(rat_compression=d1, bovine_overload=d2, rat_strain=d3, mouse_exercise=d4)
allg<-sort(unique(unlist(lapply(dss,function(x)x$gene))))
M<-data.frame(gene=allg)
for(nm in names(dss)){ x<-dss[[nm]]; M[[paste0("lfc_",nm)]]<-x$log2FC[match(allg,x$gene)]
  M[[paste0("fdr_",nm)]]<-x$adjP[match(allg,x$gene)] }
supp<-function(nm) with(M, !is.na(get(paste0("fdr_",nm))) & get(paste0("fdr_",nm))<SUP_FDR & abs(get(paste0("lfc_",nm)))>=SUP_LFC)
dir<-function(nm) sign(M[[paste0("lfc_",nm)]])
for(nm in names(dss)){ M[[paste0("sup_",nm)]]<-supp(nm) }
# consensus direction: among datasets where supported, count +/-; core if >=3 supported same sign
pos<-Reduce(`+`,lapply(names(dss),function(nm) as.integer(supp(nm) & dir(nm)>0)))
neg<-Reduce(`+`,lapply(names(dss),function(nm) as.integer(supp(nm) & dir(nm)<0)))
M$n_support_up<-pos; M$n_support_down<-neg
M$consensus<-ifelse(pos>=3,"UP",ifelse(neg>=3,"DOWN","-"))
# sensitivity: drop bovine; drop mouse
core3<-names(dss)[names(dss)!="bovine_overload"]; posB<-Reduce(`+`,lapply(core3,function(nm) as.integer(supp(nm)&dir(nm)>0))); negB<-Reduce(`+`,lapply(core3,function(nm) as.integer(supp(nm)&dir(nm)<0)))
M$consensus_noBovine<-ifelse(posB>=3,"UP",ifelse(negB>=3,"DOWN","-"))
core3m<-names(dss)[names(dss)!="mouse_exercise"]; posM<-Reduce(`+`,lapply(core3m,function(nm) as.integer(supp(nm)&dir(nm)>0))); negM<-Reduce(`+`,lapply(core3m,function(nm) as.integer(supp(nm)&dir(nm)<0)))
M$consensus_noMouse<-ifelse(posM>=3,"UP",ifelse(negM>=3,"DOWN","-"))

fwrite(M, sprintf("%s/load_core_signature.csv",RES))
core<-M[M$consensus!="-",]
cat(sprintf("\n=== CONSENSUS CORE (>=3/4 supported concordant) = %d genes (UP %d / DOWN %d) ===\n",
    nrow(core), sum(core$consensus=="UP"), sum(core$consensus=="DOWN")))
cat(sprintf("  sensitivity: drop bovine -> %d core; drop mouse -> %d core\n",
    sum(M$consensus_noBovine!="-"), sum(M$consensus_noMouse!="-")))
cat("  per-dataset genes tested:", sapply(dss,nrow), "\n")
cat("  top UP core:", paste(head(core$gene[core$consensus=="UP"],25),collapse=", "), "\n")
cat("wrote results/load_core_signature.csv\n")
