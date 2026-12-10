#!/usr/bin/env Rscript
# Audit human gene-set coverage across seven IVDD expression matrices.
#
# Usage:
#   Rscript audit_human_geneset_coverage.R \
#     --membership path/to/gene_set_membership.csv \
#     --out-dir path/to/output \
#     [--expression-root ./ivdd_pipeline/data/bulk]
#
# The membership file must contain the three user-supplied columns:
#   Gene set, Symbol, Functional category
# A fourth column (Matched cohorts) is created in the output; any pre-existing
# column of that name in the input is ignored. No gene symbols are case-folded.

required_accessions <- c(
  "GSE70362", "GSE23130", "GSE15227", "GSE17077",
  "GSE34095", "GSE147383", "GSE153761"
)

parse_args <- function(args) {
  out <- list(
    membership = NULL,
    out_dir = NULL,
    expression_root = "./ivdd_pipeline/data/bulk"
  )
  i <- 1L
  while (i <= length(args)) {
    key <- args[[i]]
    if (!key %in% c("--membership", "--out-dir", "--expression-root")) {
      stop("Unknown argument: ", key, call. = FALSE)
    }
    if (i == length(args)) stop("Missing value for ", key, call. = FALSE)
    option_name <- gsub("-", "_", sub("^--", "", key))
    out[[option_name]] <- args[[i + 1L]]
    i <- i + 2L
  }
  if (is.null(out$membership) || is.null(out$out_dir)) {
    stop("Required arguments: --membership and --out-dir", call. = FALSE)
  }
  out
}

write_csv <- function(x, file) {
  utils::write.csv(x, file, row.names = FALSE, na = "")
}

read_expression_symbols <- function(accession, expression_root) {
  path <- file.path(expression_root, accession, paste0(accession, "_expr_symbol.csv"))
  if (!file.exists(path)) {
    return(list(
      ok = FALSE, accession = accession, path = path,
      message = "Expression-matrix file does not exist", data = NULL
    ))
  }
  result <- tryCatch({
    dat <- utils::read.csv(path, check.names = FALSE, stringsAsFactors = FALSE)
    if (!"gene" %in% names(dat)) stop("Required column 'gene' is absent")
    raw <- trimws(as.character(dat$gene))
    raw <- raw[!is.na(raw) & nzchar(raw)]
    if (!length(raw)) stop("Column 'gene' contains no non-empty symbols")

    # Required normalisation route. Keep an unmatched input symbol for audit,
    # but do not manufacture a replacement by case conversion.
    mapped <- limma::alias2SymbolTable(raw, species = "Hs")
    standardised <- ifelse(is.na(mapped) | !nzchar(mapped), raw, mapped)
    status <- ifelse(is.na(mapped) | !nzchar(mapped), "unmapped_retained", "alias2SymbolTable")
    changed <- standardised != raw

    list(
      ok = TRUE, accession = accession, path = path, message = "OK",
      data = data.frame(
        Cohort = accession,
        Original_symbol = raw,
        alias2SymbolTable_symbol = mapped,
        Standardised_symbol = standardised,
        Mapping_status = status,
        Symbol_changed = changed,
        stringsAsFactors = FALSE
      )
    )
  }, error = function(e) {
    list(ok = FALSE, accession = accession, path = path, message = conditionMessage(e), data = NULL)
  })
  result
}

main <- function() {
  if (!requireNamespace("limma", quietly = TRUE)) {
    stop("Package 'limma' is required but is not installed.", call. = FALSE)
  }
  opt <- parse_args(commandArgs(trailingOnly = TRUE))
  dir.create(opt$out_dir, recursive = TRUE, showWarnings = FALSE)

  membership <- tryCatch(
    utils::read.csv(opt$membership, check.names = FALSE, stringsAsFactors = FALSE),
    error = function(e) stop("Could not read membership file: ", conditionMessage(e), call. = FALSE)
  )
  required_columns <- c("Gene set", "Symbol", "Functional category")
  missing_columns <- setdiff(required_columns, names(membership))
  if (length(missing_columns)) {
    stop("Membership file is missing required column(s): ", paste(missing_columns, collapse = ", "), call. = FALSE)
  }
  membership <- membership[, required_columns, drop = FALSE]
  membership$`Gene set` <- trimws(as.character(membership$`Gene set`))
  membership$Symbol <- trimws(as.character(membership$Symbol))
  membership$`Functional category` <- trimws(as.character(membership$`Functional category`))
  if (anyNA(membership$`Gene set`) || any(!nzchar(membership$`Gene set`)) ||
      anyNA(membership$Symbol) || any(!nzchar(membership$Symbol))) {
    stop("Membership file contains missing/empty Gene set or Symbol values.", call. = FALSE)
  }
  duplicate_rows <- duplicated(membership[c("Gene set", "Symbol")])
  if (any(duplicate_rows)) {
    stop("Membership file contains duplicated Gene set/Symbol rows; resolve them before matching.", call. = FALSE)
  }

  expected_sizes <- c("MECHANO79" = 79L, "mechanosensor panel" = 36L)
  observed_sizes <- table(membership$`Gene set`)
  if (!all(names(expected_sizes) %in% names(observed_sizes))) {
    stop("Membership file must contain gene sets named exactly: ",
         paste(names(expected_sizes), collapse = ", "), call. = FALSE)
  }
  for (set_name in names(expected_sizes)) {
    if (observed_sizes[[set_name]] != expected_sizes[[set_name]]) {
      stop("Gene-set size mismatch for ", set_name, ": expected ", expected_sizes[[set_name]],
           ", found ", observed_sizes[[set_name]], call. = FALSE)
    }
  }

  read_results <- lapply(required_accessions, read_expression_symbols, expression_root = opt$expression_root)
  input_status <- data.frame(
    Cohort = vapply(read_results, `[[`, character(1), "accession"),
    Matrix_path = vapply(read_results, `[[`, character(1), "path"),
    Read_status = ifelse(vapply(read_results, `[[`, logical(1), "ok"), "PASS", "FAIL"),
    Detail = vapply(read_results, `[[`, character(1), "message"),
    stringsAsFactors = FALSE
  )
  write_csv(input_status, file.path(opt$out_dir, "input_read_status.csv"))
  if (any(input_status$Read_status == "FAIL")) {
    stop("One or more expression matrices failed to read. See input_read_status.csv; no cohort was skipped.", call. = FALSE)
  }

  normalisation <- do.call(rbind, lapply(read_results, `[[`, "data"))
  write_csv(normalisation[normalisation$Symbol_changed, , drop = FALSE],
            file.path(opt$out_dir, "symbol_normalisation_changes.csv"))
  normalisation_summary <- do.call(rbind, lapply(split(normalisation, normalisation$Cohort), function(x) {
    data.frame(
      Cohort = x$Cohort[[1]],
      Input_rows_with_symbol = nrow(x),
      Unique_raw_symbols = length(unique(x$Original_symbol)),
      Unique_standardised_symbols = length(unique(x$Standardised_symbol)),
      Symbols_changed = sum(x$Symbol_changed),
      Unmapped_symbols_retained = sum(x$Mapping_status == "unmapped_retained"),
      stringsAsFactors = FALSE
    )
  }))
  write_csv(normalisation_summary, file.path(opt$out_dir, "symbol_normalisation_summary.csv"))

  cohort_symbols <- lapply(required_accessions, function(accession) {
    unique(normalisation$Standardised_symbol[normalisation$Cohort == accession])
  })
  names(cohort_symbols) <- required_accessions

  coverage <- membership
  matched_counts <- integer(nrow(coverage))
  missing_cohorts <- character(nrow(coverage))
  for (i in seq_len(nrow(coverage))) {
    hit <- vapply(cohort_symbols, function(symbols) coverage$Symbol[[i]] %in% symbols, logical(1))
    matched_counts[[i]] <- sum(hit)
    missing_cohorts[[i]] <- if (all(hit)) "" else paste(names(hit)[!hit], collapse = ";")
  }
  coverage$`Matched cohorts` <- paste0(matched_counts, "/", length(required_accessions))
  write_csv(coverage, file.path(opt$out_dir, "gene_set_cohort_coverage.csv"))

  low_coverage <- coverage[matched_counts < length(required_accessions), , drop = FALSE]
  low_coverage$`Missing cohorts` <- missing_cohorts[matched_counts < length(required_accessions)]
  write_csv(low_coverage, file.path(opt$out_dir, "genes_below_7_of_7_coverage.csv"))

  overall_rows <- lapply(required_accessions, function(accession) {
    present <- cohort_symbols[[accession]]
    vals <- lapply(names(expected_sizes), function(set_name) {
      symbols <- coverage$Symbol[coverage$`Gene set` == set_name]
      n_match <- sum(symbols %in% present)
      denom <- expected_sizes[[set_name]]
      data.frame(
        Cohort = accession,
        `Gene set` = set_name,
        Matched = paste0(n_match, "/", denom),
        Matched_genes = n_match,
        Total_genes = denom,
        Matching_rate_percent = 100 * n_match / denom,
        stringsAsFactors = FALSE
      )
    })
    do.call(rbind, vals)
  })
  overall <- do.call(rbind, overall_rows)
  write_csv(overall, file.path(opt$out_dir, "cohort_overall_matching_rate.csv"))

  capture.output(sessionInfo(), file = file.path(opt$out_dir, "sessionInfo.txt"))
  message("Completed coverage audit for all 7 cohorts. Output directory: ", normalizePath(opt$out_dir, winslash = "/", mustWork = FALSE))
}

main()
