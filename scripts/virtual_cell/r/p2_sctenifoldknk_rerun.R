#!/usr/bin/env Rscript
# P2 — scTenifoldKnk on the CORRECTED donor-labelled objects (DEVIATION_002 replacement plan).
#
# Modes
#   pooled              all state cells of the dataset (PRIMARY run, frozen seed 20260816)
#   lodo:<DONOR>        leave-one-donor-out stability
#   balanced:<ROUND>    donor-balanced subsampling: an EQUAL number of cells per eligible donor, so the
#                       network cannot be dominated by the donor contributing the most state cells
#
# Standing rules honoured
#   * outputs are UNSIGNED perturbation magnitudes (DEVIATION_001): distance / Z only; FC is never read
#     as an expression direction, and no signed concordance or rescue direction is computed;
#   * the KO gene itself is removed from its own benchmark universe downstream;
#   * datasets are analysed separately and never pooled with each other;
#   * seeds, subsampling rounds and LODO folds are NOT biological replicates, and the package's internal
#     p-values are NOT donor-level experimental p-values;
#   * the WT (PRE-knockout) network is saved, so degree matching can only ever use the pre-KO network.
#
# Usage: p2_sctenifoldknk_rerun.R <DATASET> <TARGET> [mode] [seed]
suppressWarnings(suppressMessages({ library(Matrix); library(scTenifoldKnk) }))
# --- compute hygiene (DEVIATION_004): env vars alone did NOT constrain this package, so the BLAS/OMP
# --- thread counts are pinned from inside R as well. taskset confinement is applied by the launcher.
try(silent = TRUE, { RhpcBLASctl::blas_set_num_threads(1); RhpcBLASctl::omp_set_num_threads(1) })
try(silent = TRUE, data.table::setDTthreads(1))
Sys.setenv(OMP_NUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1", MKL_NUM_THREADS = "1")

args   <- commandArgs(trailingOnly = TRUE)
DS     <- args[1]; TARGET <- args[2]
MODE   <- if (length(args) >= 3) args[3] else "pooled"
SEED   <- if (length(args) >= 4) as.integer(args[4]) else 20260816L   # frozen primary seed
P      <- "/path/to/user-home/ivdd_pipeline/virtual_cell_integration_20260816"
OUT    <- file.path(P, "results/P2_virtual_real_benchmark/sctenifold_rerun")
NET    <- file.path(OUT, "wt_networks"); dir.create(NET, recursive = TRUE, showWarnings = FALSE)
IN     <- file.path(OUT, paste0(DS, "_input"))
TAG    <- sprintf("%s_%s_%s_seed%d", DS, TARGET, gsub("[^A-Za-z0-9]", "-", MODE), SEED)

N_TOP_VAR <- 2000; NC_NNET <- 5; NC_NCELLS <- 300
# OPERATIONAL / RESOURCE PARAMETER — not an analysis-parameter deviation.
# scTenifoldKnk's nCores defaults to parallel::detectCores() (= 112 here), which spawned 113 threads
# and caused the 2026-08-16 CPU-oversubscription incident. It is now set explicitly. A canary
# (nCores=1 vs 8, identical input/gene order/parameters/environment) showed BIT-IDENTICAL results:
# network max|diff| = 0, Spearman(distance) = Spearman(Z) = 1.0000000000, top-100 overlap 100/100,
# identical FDR<0.05 set. See results/P2_virtual_real_benchmark/canary/canary_comparison.csv.
N_CORES <- 8L
set.seed(SEED)
cat(sprintf("[%s] %s | target %s | mode %s | seed %d\n",
            format(Sys.time(), "%H:%M:%S"), DS, TARGET, MODE, SEED))

X <- Matrix::readMM(file.path(IN, "counts.mtx"))          # genes x cells, raw counts
rownames(X) <- readLines(file.path(IN, "genes.txt"))
colnames(X) <- readLines(file.path(IN, "cells.txt"))
donors <- readLines(file.path(IN, "donors.txt"))

# ---------------------------------------------------------------- mode-specific cell selection
if (startsWith(MODE, "lodo:")) {
  drop <- sub("^lodo:", "", MODE)
  keep <- donors != drop
  cat(sprintf("  LODO: dropping donor %s (%d cells)\n", drop, sum(!keep)))
  X <- X[, keep, drop = FALSE]; donors <- donors[keep]
} else if (startsWith(MODE, "balanced:")) {
  tab <- table(donors)
  elig <- names(tab)[tab >= 100]                 # a donor needs enough state cells to contribute
  n_per <- min(tab[elig])
  idx <- unlist(lapply(elig, function(d) sample(which(donors == d), n_per)))
  cat(sprintf("  donor-balanced: %d eligible donors x %d cells = %d (largest donor cannot dominate)\n",
              length(elig), n_per, length(idx)))
  X <- X[, idx, drop = FALSE]; donors <- donors[idx]
}
cat(sprintf("  matrix: %d genes x %d cells; donors %s\n", nrow(X), ncol(X),
            paste(sort(unique(donors)), collapse = ",")))

if (!(TARGET %in% rownames(X))) {
  writeLines(sprintf("NOT_EVALUABLE\t%s\t%s\t%s\ttarget absent from the state submatrix", DS, TARGET, MODE),
             file.path(OUT, sprintf("STATUS_%s.txt", TAG)))
  stop(sprintf("target %s absent -> NOT_EVALUABLE", TARGET))
}
det <- sum(X[TARGET, ] > 0); frac <- det / ncol(X)
cat(sprintf("  %s: nonzero in %d/%d cells (%.3f%%)\n", TARGET, det, ncol(X), 100 * frac))

v  <- apply(X, 1, function(r) var(as.numeric(r)))
hv <- names(sort(v, decreasing = TRUE))[seq_len(min(N_TOP_VAR, length(v)))]
forced <- !(TARGET %in% hv)   # recorded: the package can be forced to include a low-expressed target,
hv <- unique(c(hv, TARGET))   # so a successful run is NOT evidence that the target is evaluable
X  <- X[hv, , drop = FALSE]
cat(sprintf("  network gene space: %d genes (target forced in: %s)\n", nrow(X), forced))

t0 <- Sys.time()
res <- scTenifoldKnk(countMatrix = as.matrix(X), gKO = TARGET, qc_minLSize = 0,
                     nc_nNet = NC_NNET, nc_nCells = NC_NCELLS, nc_q = 0.9, td_K = 3, ma_nDim = 2,
                     nCores = N_CORES)
mins <- as.numeric(difftime(Sys.time(), t0, units = "mins"))
cat(sprintf("  finished in %.1f min\n", mins))

# ---------------------------------------------------------------- WT (PRE-knockout) network degree
WT   <- as.matrix(res$tensorNetworks$WT)
absW <- abs(WT)
thr  <- as.numeric(quantile(absW[absW > 0], 0.99))     # frozen edge rule: top 1% of scored pairs
deg <- data.frame(gene = rownames(WT),
                  wt_weighted_degree = rowSums(absW) + colSums(absW),
                  wt_top1pct_degree  = rowSums(absW >= thr) + colSums(absW >= thr),
                  network = "WT (pre-knockout) — never the post-KO network",
                  dataset = DS, target = TARGET, mode = MODE, seed = SEED,
                  n_genes = nrow(WT), n_cells = ncol(X), edge_threshold_top1pct = thr)
write.csv(deg, file.path(NET, sprintf("wt_degree_%s.csv", TAG)), row.names = FALSE)
saveRDS(Matrix(WT, sparse = TRUE), file.path(NET, sprintf("wt_network_%s.rds", TAG)))

dr <- res$diffRegulation
dr$dataset <- DS; dr$ko_target <- TARGET; dr$mode <- MODE; dr$seed <- SEED
dr$n_genes <- nrow(X); dr$n_cells <- ncol(X); dr$n_donors <- length(unique(donors))
dr$semantics <- "UNSIGNED perturbation magnitude (use distance or Z); FC is NOT an expression direction"
write.csv(dr, file.path(OUT, sprintf("sctenifoldknk_%s.csv", TAG)), row.names = FALSE)

write.csv(data.frame(dataset = DS, target = TARGET, mode = MODE, seed = SEED,
                     n_genes = nrow(X), n_cells = ncol(X), n_donors = length(unique(donors)),
                     donors = paste(sort(unique(donors)), collapse = ";"),
                     target_nonzero_cells = det, target_detection_fraction = frac,
                     target_forced_into_hvg = forced, runtime_min = mins,
                     nCores = N_CORES,
                     effective_internal_seed_for_tensorDecomposition = 1L,
                     seed_note = paste("external seed", SEED, "governs makeNetworks cell sampling;",
                                       "scTenifoldNet::tensorDecomposition hard-codes set.seed(1),",
                                       "so the effective seed from that step onward is 1"),
                     status = "OK"),
          file.path(OUT, sprintf("meta_%s.csv", TAG)), row.names = FALSE)
cat(sprintf("SCTENIFOLD_DONE %s\n", TAG))
