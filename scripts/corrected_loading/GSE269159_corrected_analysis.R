#!/usr/bin/env Rscript
# GSE269159 CORRECTED analysis (P0-1).
# Fixes two errors in the previous pass:
#  (1) the 80% supraphysiological arm WAS deposited (nt_l / ntc_l / piezo1_l) — previously mis-reported as absent;
#  (2) PIEZO1 "dependence" had been tested with the SUPRAphysiological+transduction arm against a
#      PHYSIOLOGICAL-load reference — mixing load regimes and experimental blocks.
# Blocks are analysed SEPARATELY (pharmacology vs transduction); no naive cross-block group tests.
# Gene sets are FROZEN (20-gene CompressionCore, 7-gene inflammation-independent subcore) — never re-selected here.
suppressPackageStartupMessages({library(edgeR);library(limma);library(data.table)})
IV  <- "/path/to/user-home/ivdd_pipeline"
OUT <- file.path(IV,"results/GSE269159_corrected")
man <- fread(file.path(OUT,"GSE269159_sample_manifest_validated.csv"))

## ---------- counts -> gene(symbol) matrix ----------
g   <- fread("/path/to/public-data/load_sig/geo/GSE269159_counts.csv.gz")
sym <- toupper(as.character(g[["external_gene_name"]]))
cols<- grep("^sample\\.", names(g), value=TRUE)
mat <- rowsum(as.matrix(g[,..cols]), group=sym, reorder=FALSE)
mat <- mat[rownames(mat)!="" & !is.na(rownames(mat)), ]
armOf <- function(cn) sub("_n\\d+$","", sub("^sample\\.","",cn))
tpOf  <- function(cn) sub("^sample\\.(t[39])_.*","\\1",cn)
stopifnot(all(sort(unique(armOf(cols))) == sort(unique(man$matrix_arm_full))))

## ---------- frozen gene sets ----------
core  <- fread(file.path(IV,"results/load_core_signature.csv"))
CORE  <- core$gene; DIR <- setNames(ifelse(core$direction=="UP",1,-1), core$gene)
SUB   <- readLines(file.path(IV,"results/load_core_inflammation_independent.txt")); SUB <- SUB[nzchar(SUB)]
SETS  <- list(CompressionCore=CORE, InflammIndepSubcore=SUB)

## ---------- helpers ----------
pick <- function(arms, tps=c("t3","t9")) cols[armOf(cols) %in% as.vector(outer(tps, arms, function(a,b) paste0(a,"_",b)))]

# limma-voom fit for an arbitrary sample set + design; returns fit + voom object
fit_de <- function(sc, design, coef){
  d <- DGEList(round(mat[,sc,drop=FALSE]))
  keep <- filterByExpr(d, design=design); d <- d[keep,,keep.lib.sizes=FALSE]; d <- calcNormFactors(d)
  v <- voom(d, design); f <- eBayes(lmFit(v, design))
  tt <- topTable(f, coef=coef, number=Inf, sort.by="none")
  list(v=v, fit=f, tt=data.frame(gene=rownames(tt), logFC=tt$logFC, P=tt$P.Value, FDR=tt$adj.P.Val))
}

# competitive gene-set test with inter-gene correlation (camera)
camera_sets <- function(v, design, contrast_coef){
  idx <- lapply(SETS, function(s) which(rownames(v) %in% s))
  idx <- idx[sapply(idx, length) >= 3]
  if(!length(idx)) return(NULL)
  cam <- camera(v, idx, design, contrast=contrast_coef)
  data.frame(geneset=rownames(cam), camera_n=cam$NGenes, camera_direction=cam$Direction,
             camera_P=cam$PValue, camera_FDR=cam$FDR)
}

# sample-level DIRECTIONAL module score + linear model -> effect, 95% CI, exact P
module_lm <- function(sc, grp, tp, setname){
  genes <- intersect(SETS[[setname]], rownames(mat))
  d <- DGEList(round(mat[,sc,drop=FALSE])); d <- calcNormFactors(d)
  lc <- cpm(d, log=TRUE, prior.count=3)[genes,,drop=FALSE]
  z  <- t(scale(t(lc)))                                   # z per gene across the samples in this contrast
  s  <- DIR[genes]; s[is.na(s)] <- 1
  score <- colMeans(z * s, na.rm=TRUE)                    # signed module score (frozen directions)
  df <- data.frame(score=score, grp=grp, tp=tp)
  m  <- if(length(unique(tp))>1) lm(score ~ tp + grp, data=df) else lm(score ~ grp, data=df)
  cf <- tail(rownames(summary(m)$coefficients),1)
  est<- summary(m)$coefficients[cf,"Estimate"]; se <- summary(m)$coefficients[cf,"Std. Error"]
  p  <- summary(m)$coefficients[cf,"Pr(>|t|)"];  dfree <- m$df.residual
  tc <- qt(0.975, dfree)
  data.frame(geneset=setname, n_genes=length(genes), module_effect=est,
             ci_lo=est-tc*se, ci_hi=est+tc*se, module_P=p, df=dfree)
}

# direction concordance of the frozen core vs a contrast's logFC
concord <- function(tt, setname){
  genes <- intersect(SETS[[setname]], tt$gene)
  lf <- setNames(tt$logFC[match(genes, tt$gene)], genes); lf <- lf[!is.na(lf) & lf!=0]
  ok <- sum(sign(lf) == DIR[names(lf)]); n <- length(lf)
  bt <- binom.test(ok, n, 0.5)
  data.frame(geneset=setname, n_tested=n, n_concordant=ok,
             pct_concordant=100*ok/n, binom_P=bt$p.value)
}

## ---------- contrast definitions ----------
# two-group contrast (case vs ref) within one experimental block
two_group <- function(caseArm, refArm, label, block, regime, tps=c("t3","t9")){
  sc <- c(pick(caseArm,tps), pick(refArm,tps)); if(!length(sc)) return(NULL)
  grp<- factor(ifelse(armOf(sc) %in% paste0(rep(tps,each=1),"_",caseArm) |
                      grepl(paste0("_",caseArm,"$"), armOf(sc)), "case","ref"), levels=c("ref","case"))
  tp <- factor(sapply(sc,tpOf))
  design <- if(length(unique(tp))>1) model.matrix(~tp+grp) else model.matrix(~grp)
  co <- tail(colnames(design),1)
  r  <- fit_de(sc, design, co)
  cam<- camera_sets(r$v, design, co)
  mods<- do.call(rbind, lapply(names(SETS), function(s) module_lm(sc, grp, tp, s)))
  con <- do.call(rbind, lapply(names(SETS), function(s) concord(r$tt, s)))
  list(label=label, block=block, regime=regime, tps=paste(tps,collapse="+"),
       tt=r$tt, cam=cam, mod=mods, con=con, n=length(sc))
}

# 2x2 interaction: (case_pert - ref_pert) - (case_ctrl - ref_ctrl)
interaction2x2 <- function(caseCtrl, refCtrl, casePert, refPert, label, block, regime, tps=c("t3","t9")){
  sc <- c(pick(refCtrl,tps), pick(caseCtrl,tps), pick(refPert,tps), pick(casePert,tps))
  a  <- armOf(sc)
  load<- factor(ifelse(grepl(paste0("_(",caseCtrl,"|",casePert,")$"), a),"load","fs"), levels=c("fs","load"))
  pert<- factor(ifelse(grepl(paste0("_(",refPert,"|",casePert,")$"), a),"pert","ctrl"), levels=c("ctrl","pert"))
  tp  <- factor(sapply(sc,tpOf))
  design <- if(length(unique(tp))>1) model.matrix(~tp+load*pert) else model.matrix(~load*pert)
  ic <- grep(":", colnames(design), value=TRUE)[1]
  r  <- fit_de(sc, design, ic)
  cam<- camera_sets(r$v, design, ic)
  # module-level interaction on the signed score
  genes <- intersect(SETS[["CompressionCore"]], rownames(mat))
  d<-DGEList(round(mat[,sc,drop=FALSE])); d<-calcNormFactors(d)
  lc<-cpm(d,log=TRUE,prior.count=3)[genes,,drop=FALSE]; z<-t(scale(t(lc)))
  s<-DIR[genes]; s[is.na(s)]<-1
  mods <- do.call(rbind, lapply(names(SETS), function(sn){
    gg<-intersect(SETS[[sn]],rownames(mat))
    lcx<-cpm(d,log=TRUE,prior.count=3)[gg,,drop=FALSE]; zx<-t(scale(t(lcx)))
    sx<-DIR[gg]; sx[is.na(sx)]<-1
    df<-data.frame(score=colMeans(zx*sx,na.rm=TRUE), load=load, pert=pert, tp=tp)
    m<-if(length(unique(tp))>1) lm(score~tp+load*pert,data=df) else lm(score~load*pert,data=df)
    cn<-grep(":",rownames(summary(m)$coefficients),value=TRUE)[1]
    est<-summary(m)$coefficients[cn,"Estimate"]; se<-summary(m)$coefficients[cn,"Std. Error"]
    p<-summary(m)$coefficients[cn,"Pr(>|t|)"]; tc<-qt(0.975,m$df.residual)
    data.frame(geneset=sn, n_genes=length(gg), module_effect=est, ci_lo=est-tc*se, ci_hi=est+tc*se,
               module_P=p, df=m$df.residual)}))
  list(label=label, block=block, regime=regime, tps=paste(tps,collapse="+"),
       tt=r$tt, cam=cam, mod=mods, con=NULL, n=length(sc))
}

## ---------- run all contrasts ----------
RES <- list()
add <- function(x) if(!is.null(x)) RES[[length(RES)+1]] <<- x

for(TP in list(c("t3","t9"), "t3", "t9")){
  lab <- if(length(TP)>1) "joint(t3+t9,timepoint-adjusted)" else TP
  ## A. TRPV4 / physiological (pharmacology block)
  add(two_group("l_dmso","fs_dmso",  sprintf("A1_physLoad_vs_freeSwelling [%s]",lab),"pharmacology","physiologic_10pct",TP))
  add(two_group("101_dmso","fs_dmso",sprintf("A2_GSK101agonist_vs_vehicle [%s]",lab),"pharmacology","no_load",TP))
  add(two_group("fs_205","fs_dmso",  sprintf("A3_GSK205antagonist_alone_vs_vehicle [%s]",lab),"pharmacology","no_load",TP))
  add(two_group("l_205","fs_205",    sprintf("A4_physLoad_under_GSK205 [%s]",lab),"pharmacology","physiologic_10pct",TP))
  add(interaction2x2("l_dmso","fs_dmso","l_205","fs_205",
                     sprintf("A5_INTERACTION_physLoad_x_GSK205 [%s]",lab),"pharmacology","physiologic_10pct",TP))
  ## B. PIEZO1 / supraphysiological (transduction block)
  add(two_group("nt_l","nt_fs",         sprintf("B1_supraLoad_nonTransduced [%s]",lab),"transduction","supraphysiologic_80pct",TP))
  add(two_group("ntc_l","ntc_fs",       sprintf("B2_supraLoad_siNTC [%s]",lab),"transduction","supraphysiologic_80pct",TP))
  add(two_group("piezo1_l","piezo1_fs", sprintf("B3_supraLoad_siPIEZO1 [%s]",lab),"transduction","supraphysiologic_80pct",TP))
  add(interaction2x2("ntc_l","ntc_fs","piezo1_l","piezo1_fs",
                     sprintf("B4_INTERACTION_supraLoad_x_siPIEZO1 [%s]",lab),"transduction","supraphysiologic_80pct",TP))
  add(two_group("ntc_y","ntc_fs",       sprintf("B5_Yoda1_siNTC [%s]",lab),"transduction","no_load",TP))
  add(two_group("nt_y","nt_fs",         sprintf("B6_Yoda1_nonTransduced [%s]",lab),"transduction","no_load",TP))
  add(two_group("piezo1_y","piezo1_fs", sprintf("B7_Yoda1_siPIEZO1 [%s]",lab),"transduction","no_load",TP))
  add(interaction2x2("ntc_y","ntc_fs","piezo1_y","piezo1_fs",
                     sprintf("B8_INTERACTION_Yoda1_x_siPIEZO1 [%s]",lab),"transduction","no_load",TP))
  ## C. IL-1
  add(two_group("il_dmso","fs_dmso",    sprintf("C1_IL1_vs_freeSwelling [%s]",lab),"pharmacology","no_load",TP))
}

## ---------- assemble outputs ----------
gene_rows <- rbindlist(lapply(RES, function(r){
  x <- as.data.table(r$tt); x[, `:=`(contrast=r$label, block=r$block, load_regime=r$regime, timepoints=r$tps, n_samples=r$n)]
  x[, in_CompressionCore := gene %in% CORE][, in_InflammIndepSubcore := gene %in% SUB][]
}), fill=TRUE)
fwrite(gene_rows, file.path(OUT,"GSE269159_all_contrasts_genelevel.csv.gz"))
fwrite(gene_rows[in_CompressionCore==TRUE | in_InflammIndepSubcore==TRUE],
       file.path(OUT,"GSE269159_all_contrasts_genelevel.csv"))

mod_rows <- rbindlist(lapply(RES, function(r){
  m <- as.data.table(r$mod); if(!nrow(m)) return(NULL)
  cm <- if(!is.null(r$cam)) as.data.table(r$cam) else NULL
  if(!is.null(cm)) m <- merge(m, cm, by="geneset", all.x=TRUE)
  cn <- if(!is.null(r$con)) as.data.table(r$con)[,.(geneset,n_tested,n_concordant,pct_concordant,binom_P)] else NULL
  if(!is.null(cn)) m <- merge(m, cn, by="geneset", all.x=TRUE)
  m[, `:=`(contrast=r$label, block=r$block, load_regime=r$regime, timepoints=r$tps, n_samples=r$n)][]
}), fill=TRUE)
mod_rows[, module_FDR := p.adjust(module_P, method="BH")]
if("camera_P" %in% names(mod_rows)) mod_rows[, camera_FDR_global := p.adjust(camera_P, method="BH")]
setcolorder(mod_rows, c("contrast","block","load_regime","timepoints","geneset","n_genes","n_samples",
                        "module_effect","ci_lo","ci_hi","module_P","module_FDR"))
fwrite(mod_rows, file.path(OUT,"GSE269159_module_effects.csv"))

fwrite(mod_rows[grepl("GSK205|GSK101|physLoad", contrast)], file.path(OUT,"GSE269159_TRPV4_interaction.csv"))
fwrite(mod_rows[grepl("siPIEZO1|Yoda1|supraLoad", contrast)], file.path(OUT,"GSE269159_PIEZO1_interaction.csv"))

cat("\n=== MODULE-LEVEL RESULTS (frozen gene sets; effect, 95% CI, exact P) ===\n")
print(mod_rows[timepoints=="t3+t9", .(contrast, geneset, n_genes, module_effect=round(module_effect,3),
      CI=sprintf("(%.2f,%.2f)",ci_lo,ci_hi), P=signif(module_P,3), FDR=signif(module_FDR,3),
      camera_P=signif(camera_P,3), concord=pct_concordant)], nrow=100)
saveRDS(RES, file.path(OUT,"contrast_objects.rds"))
cat("\nwrote manifest-driven outputs to", OUT, "\n")
