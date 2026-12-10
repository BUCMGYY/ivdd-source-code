#!/usr/bin/env Rscript
# Canary: does the official public parameter nCores change any numerical result?
#
# nCores is a RESOURCE parameter (default = parallel::detectCores() = 112 on this host, which is the
# documented cause of the 113-thread contention). This canary runs the SAME input, SAME gene order,
# SAME analysis parameters and SAME software environment twice, differing ONLY in nCores (1 vs 8).
#
# Usage: canary_ncores.R <NCORES>
suppressWarnings(suppressMessages({ library(Matrix); library(scTenifoldKnk) }))
try(silent = TRUE, { RhpcBLASctl::blas_set_num_threads(1); RhpcBLASctl::omp_set_num_threads(1) })
try(silent = TRUE, data.table::setDTthreads(1))

NC     <- as.integer(commandArgs(trailingOnly = TRUE)[1])
P      <- "/path/to/user-home/ivdd_pipeline/virtual_cell_integration_20260816"
OUT    <- file.path(P, "results/P2_virtual_real_benchmark/canary")
IN     <- file.path(P, "results/P2_virtual_real_benchmark/sctenifold_rerun/GSE165722_input")
DS <- "GSE165722"; TARGET <- "TRPV4"; SEED <- 20260816L
N_GENES <- 300L          # reduced gene space so the canary is quick; identical for both arms
NC_NNET <- 5; NC_NCELLS <- 300

set.seed(SEED)
X <- Matrix::readMM(file.path(IN, "counts.mtx"))
rownames(X) <- readLines(file.path(IN, "genes.txt"))
colnames(X) <- readLines(file.path(IN, "cells.txt"))

# deterministic gene selection -> byte-identical gene order in both arms
v  <- apply(X, 1, function(r) var(as.numeric(r)))
hv <- names(sort(v, decreasing = TRUE))[seq_len(N_GENES)]
hv <- unique(c(hv, TARGET))
hv <- sort(hv)                      # sorted => order cannot depend on tie-breaking
X  <- as.matrix(X[hv, , drop = FALSE])
cat(sprintf("[nCores=%d] input %d genes x %d cells; gene-order sha: %s\n", NC, nrow(X), ncol(X),
            substr(digest::digest(rownames(X)), 1, 16)))

gc(reset = TRUE)
t0 <- Sys.time(); c0 <- proc.time()
set.seed(SEED)                      # external seed set immediately before the call, both arms
res <- scTenifoldKnk(countMatrix = X, gKO = TARGET, qc_minLSize = 0,
                     nc_nNet = NC_NNET, nc_nCells = NC_NCELLS, nc_q = 0.9,
                     td_K = 3, ma_nDim = 2, nCores = NC)
wall <- as.numeric(difftime(Sys.time(), t0, units = "mins"))
cpu  <- (proc.time() - c0)[["elapsed"]]
cput <- sum((proc.time() - c0)[c("user.self", "sys.self", "user.child", "sys.child")], na.rm = TRUE)
peak <- sum(gc()[, "max used"] * c(8, 8)) / 1024        # approximate peak MB

WT <- as.matrix(res$tensorNetworks$WT); KO <- as.matrix(res$tensorNetworks$KO)
saveRDS(list(WT = WT, KO = KO, DR = res$diffRegulation,
             genes = rownames(WT), wall_min = wall, cpu_s = cput, peak_MB = peak,
             nCores = NC, seed = SEED, n_genes = nrow(X), n_cells = ncol(X)),
        file.path(OUT, sprintf("canary_nCores%d.rds", NC)))
cat(sprintf("[nCores=%d] done: wall %.2f min, CPU %.0f s, peak ~%.0f MB\n", NC, wall, cput, peak))
cat(sprintf("CANARY_DONE %d\n", NC))
