#!/usr/bin/env Rscript
# Build the auditable three-column membership input from the project's frozen
# R gene-set definitions. This script does not perform matching.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) {
  stop("Usage: Rscript build_human_geneset_membership.R <genesets.R> <output.csv>", call. = FALSE)
}
geneset_file <- args[[1]]
output_file <- args[[2]]
if (!file.exists(geneset_file)) stop("Missing gene-set definition file: ", geneset_file, call. = FALSE)

source(geneset_file, local = TRUE)
if (!exists("MECHANO_79") || !exists("MECHANOSENSOR_PANEL")) {
  stop("genesets.R must define MECHANO_79 and MECHANOSENSOR_PANEL", call. = FALSE)
}
if (length(MECHANO_79) != 79L || length(unique(MECHANO_79)) != 79L) {
  stop("MECHANO_79 must contain 79 unique symbols", call. = FALSE)
}
if (length(MECHANOSENSOR_PANEL) != 36L || length(unique(MECHANOSENSOR_PANEL)) != 36L) {
  stop("MECHANOSENSOR_PANEL must contain 36 unique symbols", call. = FALSE)
}

channel <- c("PIEZO1", "PIEZO2", "TRPV4", "TRPC1", "TRPC6", "TRPM7")
adhesion <- c("ITGB1", "ITGA5", "ITGAV", "ITGB3", "PTK2", "TLN1", "VCL", "PXN")
contractility <- c("RHOA", "ROCK1", "ROCK2", "MYH9", "MYL9", "ACTN1", "FLNA", "DIAPH3")
linc_lamina <- c("LMNA", "SUN1", "SUN2", "SYNE1", "SYNE2")
effectors <- c("YAP1", "WWTR1", "TEAD1", "TEAD2", "TEAD3", "TEAD4", "MRTFA", "MRTFB", "SRF")

panel_category <- rep(NA_character_, length(MECHANOSENSOR_PANEL))
panel_category[MECHANOSENSOR_PANEL %in% channel] <- "Mechanosensitive ion channel"
panel_category[MECHANOSENSOR_PANEL %in% adhesion] <- "Force-transmitting adhesion"
panel_category[MECHANOSENSOR_PANEL %in% contractility] <- "Cytoskeletal contractility"
panel_category[MECHANOSENSOR_PANEL %in% linc_lamina] <- "LINC/lamina"
panel_category[MECHANOSENSOR_PANEL %in% effectors] <- "Nuclear mechanotransduction effector"
if (anyNA(panel_category)) stop("A mechanosensor symbol lacks a category", call. = FALSE)

membership <- rbind(
  data.frame(
    `Gene set` = "MECHANO79",
    Symbol = MECHANO_79,
    `Functional category` = "Literature-curated mechanics pathway",
    check.names = FALSE,
    stringsAsFactors = FALSE
  ),
  data.frame(
    `Gene set` = "mechanosensor panel",
    Symbol = MECHANOSENSOR_PANEL,
    `Functional category` = panel_category,
    check.names = FALSE,
    stringsAsFactors = FALSE
  )
)
dir.create(dirname(output_file), recursive = TRUE, showWarnings = FALSE)
utils::write.csv(membership, output_file, row.names = FALSE, na = "")
message("Wrote ", nrow(membership), " rows to ", normalizePath(output_file, winslash = "/", mustWork = FALSE))
