# Source code

**Identifying Load-Responsive Candidate Genes in Intervertebral Disc Degeneration: Insights from Cross-Species Transcriptomics and Computational Perturbation**

This repository contains the source code and environment specifications used for the manuscript analysis.

## Contents

- `scripts/figures_and_sensitivity/`: figure-generation and sensitivity-analysis scripts.
- `scripts/loading_human_context/`: loading-response and human-cohort analyses.
- `scripts/public_cohorts/`: public-cohort processing utilities and WGCNA scripts.
- `scripts/single_cell/`: single-cell reconstruction and donor-level analysis scripts.
- `scripts/virtual_cell/`: scPRINT and scTenifoldKnk analysis scripts.
- `scripts/structural/`: docking and molecular-dynamics analysis scripts and recorded launch wrappers.
- `scripts/corrected_loading/`: corrected loading-analysis and QA scripts.
- `scripts/data_provenance/`: provenance and final QA utilities.
- `environments/`: Conda environment specifications with machine-specific prefixes removed.

## Scope of this repository

The source code and environment specifications are provided here. The public input datasets are obtained from the repositories and accessions listed in the manuscript and in `Data and code availability statement.md`. Scripts that previously used machine-specific paths now contain generic path placeholders; configure input and output locations for your own environment before running them.

## Availability and licensing

The public data sources and accession numbers are listed in the manuscript's Data and code availability section. This source code release does not grant rights to third-party software, pretrained model weights, public datasets, or structures. No software licence has been assigned to this release; add a licence only after the authors and their institution confirm the applicable rights.

## Reproducibility notes

The scripts represent the analysis code supplied for the study. They are not a self-contained workflow because the required input data, model weights, and some external software are obtained separately. Consult the relevant environment file and script comments for dependencies and expected input formats. Verify the configured paths and software versions before execution.

`CODE_MANIFEST_SHA256.txt` lists the SHA-256 checksum of every file in this release.
