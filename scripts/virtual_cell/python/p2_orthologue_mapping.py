#!/usr/bin/env python3
"""P2 step 1 — formal one-to-one orthologue mapping to human, per the frozen analysis plan.

Why this is necessary (documented, not assumed):
  the canonical GSE269159 gene-level table carries `toupper(external_gene_name)` of *pig* genes
  (`scripts_used/GSE269159_corrected_analysis.R:16`), and GSE216445 ships rat RGD symbols. Symbol
  upper-casing alone is explicitly NOT acceptable for P2 (ANALYSIS_PLAN_FROZEN.md section 4), so the
  mapping is rebuilt from the Ensembl gene IDs in the upstream quantification files via Ensembl
  BioMart one-to-one orthologues.

Outputs (results/P2_virtual_real_benchmark/):
  orthologue_map_pig_human.tsv, orthologue_map_rat_human.tsv,
  orthologue_mapping_QA.tsv, orthologue_mapping_attrition.tsv, orthologue_source_provenance.json
Ambiguous (one2many / many2many) mappings are DROPPED and counted, never silently collapsed.
"""
import warnings; warnings.simplefilter("ignore")
import os, io, json, urllib.parse, hashlib, datetime, urllib.request, urllib.error
import pandas as pd

IV = "/path/to/user-home/ivdd_pipeline"
P = f"{IV}/virtual_cell_integration_20260816"
OUT = f"{P}/results/P2_virtual_real_benchmark"
os.makedirs(OUT, exist_ok=True)
MART = "https://www.ensembl.org/biomart/martservice"
NOW = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

def log(m): print(f"[{datetime.datetime.now(datetime.timezone.utc):%H:%M:%S}] {m}", flush=True)
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

MIRRORS = [MART, "https://useast.ensembl.org/biomart/martservice",
           "https://asia.ensembl.org/biomart/martservice",
           "http://www.ensembl.org/biomart/martservice"]
def biomart(xml, timeout=900, attempts=4):
    """BioMart is flaky (HTTP 500); retry across official mirrors and record which one served."""
    import time
    last = None
    for a in range(attempts):
        for url in MIRRORS:
            try:
                data = urllib.parse.urlencode({"query": xml}).encode()
                req = urllib.request.Request(url, data=data, headers={"User-Agent": "ivdd-p2/1.0"})
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    txt = r.read().decode("utf-8", "replace")
                if txt.lstrip().lower().startswith("<!doctype") or "Query ERROR" in txt[:400]:
                    last = f"service returned an error page via {url}"; continue
                prov["served_by"] = url
                return txt
            except Exception as e:
                last = f"{type(e).__name__} via {url}"
        log(f"  BioMart attempt {a+1}/{attempts} failed ({last}); backing off")
        time.sleep(20 * (a + 1))
    raise RuntimeError(f"BioMart unreachable after {attempts} rounds: {last}")

QRY = """<?xml version="1.0" encoding="UTF-8"?><!DOCTYPE Query>
<Query virtualSchemaName="default" formatter="TSV" header="1" uniqueRows="1" datasetConfigVersion="0.6">
 <Dataset name="{ds}" interface="default">
  <Attribute name="ensembl_gene_id"/>
  <Attribute name="external_gene_name"/>
  <Attribute name="hsapiens_homolog_ensembl_gene"/>
  <Attribute name="hsapiens_homolog_associated_gene_name"/>
  <Attribute name="hsapiens_homolog_orthology_type"/>
  <Attribute name="hsapiens_homolog_orthology_confidence"/>
 </Dataset>
</Query>"""

# ---------------------------------------------------------------- record the service version
log("querying BioMart registry for the release actually served")
import re
release = "UNRECORDED"
for u in [f"{MART}?type=registry", "http://www.ensembl.org/biomart/martservice?type=registry",
          "https://rest.ensembl.org/info/data?content-type=application/json"]:
    try:
        reg = urllib.request.urlopen(u, timeout=120).read().decode()
        m = re.search(r'database="([^"]*ensembl_mart_[0-9]+)"', reg) or re.search(r'"releases":\s*\[\s*(\d+)', reg)
        if m: release = m.group(1) if m.group(1).startswith("ensembl") else f"Ensembl release {m.group(1)}"; break
    except Exception as e:
        log(f"  registry probe failed at {u.split('?')[0]}: {type(e).__name__}")
log(f"  registry database = {release}")

prov = dict(queried_utc=NOW, service=MART, registry_database=release,
            method="Ensembl BioMart one-to-one orthologues (hsapiens_homolog_orthology_type == "
                   "'ortholog_one2one'); symbol upper-casing is NOT used",
            fallback_used=False, sources={})

qa, attr, maps = [], [], {}
SPEC = [("pig", "sscrofa_gene_ensembl", "GSE269159",
         "/path/to/public-data/load_sig/geo/GSE269159_counts.csv.gz", "ensembl_gene_id", "external_gene_name"),
        ("rat", "rnorvegicus_gene_ensembl", "GSE216445",
         "/path/to/public-data/load_sig/geo/GSE216445_TPM.txt.gz", "gene_id", "gene_name")]

for species, ds, acc, srcfile, idcol, symcol in SPEC:
    log(f"=== {species} ({ds}) for {acc} ===")
    # (a) genes actually measured in that dataset, read from the upstream quantification file
    sep = "\t" if srcfile.endswith(".txt.gz") else ","
    src = pd.read_csv(srcfile, sep=sep, usecols=[idcol, symcol])
    src = src.rename(columns={idcol: "src_gene_id", symcol: "src_symbol"}).drop_duplicates("src_gene_id")
    prov["sources"][acc] = dict(file=srcfile, sha256=sha(srcfile), n_genes=int(len(src)),
                                id_column=idcol, symbol_column=symcol)
    log(f"  upstream measured genes: {len(src)}")

    # (b) BioMart orthologue table
    txt = biomart(QRY.format(ds=ds))
    bm = pd.read_csv(io.StringIO(txt), sep="\t")
    bm.columns = ["src_gene_id", "src_symbol_ens", "human_ensembl", "human_symbol",
                  "orthology_type", "orthology_confidence"]
    log(f"  BioMart rows: {len(bm)}")

    m = src.merge(bm, on="src_gene_id", how="left")
    n_src = len(src)
    no_record = m["orthology_type"].isna().sum()
    one2one = m[m["orthology_type"] == "ortholog_one2one"].copy()
    one2many = m[m["orthology_type"] == "ortholog_one2many"]
    many2many = m[m["orthology_type"] == "ortholog_many2many"]

    # a one2one row may still repeat if BioMart returns duplicates; require a unique human partner
    cnt_fwd = one2one.groupby("src_gene_id")["human_ensembl"].nunique()
    cnt_rev = one2one.groupby("human_ensembl")["src_gene_id"].nunique()
    bad_fwd = set(cnt_fwd[cnt_fwd > 1].index); bad_rev = set(cnt_rev[cnt_rev > 1].index)
    clean = one2one[~one2one.src_gene_id.isin(bad_fwd) & ~one2one.human_ensembl.isin(bad_rev)]
    clean = clean.dropna(subset=["human_symbol"])
    clean = clean[clean.human_symbol.astype(str).str.len() > 0].drop_duplicates("src_gene_id")

    # how many would a naive toupper() have "mapped", and how often would it disagree?
    naive = src.assign(naive=src.src_symbol.astype(str).str.upper())
    chk = clean.merge(naive[["src_gene_id", "naive"]], on="src_gene_id")
    naive_agrees = int((chk.naive == chk.human_symbol.astype(str).str.upper()).sum())
    naive_disagrees = int(len(chk) - naive_agrees)

    maps[species] = clean[["src_gene_id", "src_symbol", "human_ensembl", "human_symbol",
                           "orthology_confidence"]]
    maps[species].to_csv(f"{OUT}/orthologue_map_{species}_human.tsv", sep="\t", index=False)

    for k, v, note in [
        ("upstream measured genes", n_src, f"from {os.path.basename(srcfile)}"),
        ("no orthology record", no_record, "no human homologue reported by BioMart"),
        ("ortholog_one2one", len(one2one), "candidate one-to-one rows"),
        ("ortholog_one2many (DROPPED)", len(one2many), "ambiguous; dropped, never collapsed"),
        ("ortholog_many2many (DROPPED)", len(many2many), "ambiguous; dropped, never collapsed"),
        ("dropped: duplicate human partner", len(bad_fwd | bad_rev),
         "one2one rows failing the reciprocal-uniqueness check"),
        ("FINAL usable one-to-one map", len(clean), "P2 mapping universe for this dataset"),
        ("naive toupper() agrees with the orthologue symbol", naive_agrees, "for reference only"),
        ("naive toupper() DISAGREES", naive_disagrees,
         "genes where the frozen table's upper-cased symbol is not the human orthologue symbol"),
    ]:
        attr.append(dict(species=species, accession=acc, item=k, n=int(v),
                         pct_of_measured=round(100 * v / n_src, 3), note=note))

    qa.append(dict(species=species, accession=acc, item="mapping coverage",
                   value=f"{len(clean)}/{n_src} ({100*len(clean)/n_src:.1f}%)",
                   verdict="PASS" if len(clean) / n_src > 0.5 else "REVIEW",
                   note="fraction of measured genes carried into the human universe"))
    qa.append(dict(species=species, accession=acc, item="ambiguous mappings dropped",
                   value=int(len(one2many) + len(many2many) + len(bad_fwd | bad_rev)),
                   verdict="PASS", note="dropped and counted; never silently collapsed"))
    qa.append(dict(species=species, accession=acc, item="naive upper-casing disagreement",
                   value=naive_disagrees, verdict="PASS",
                   note="quantifies why symbol upper-casing is not acceptable for P2"))
    log(f"  final one-to-one: {len(clean)}  (naive toupper would disagree on {naive_disagrees})")

# ---------------------------------------------------------------- predeclared targets
tg = []
for species in maps:
    mm = maps[species]
    for g in ["PIEZO1", "TRPV4", "YAP1", "WWTR1"]:
        hit = mm[mm.human_symbol.astype(str).str.upper() == g]
        tg.append(dict(species=species, target=g, mapped=bool(len(hit)),
                       src_gene_id=hit.src_gene_id.iloc[0] if len(hit) else "",
                       src_symbol=hit.src_symbol.iloc[0] if len(hit) else "",
                       human_ensembl=hit.human_ensembl.iloc[0] if len(hit) else "",
                       confidence=hit.orthology_confidence.iloc[0] if len(hit) else ""))
pd.DataFrame(tg).to_csv(f"{OUT}/orthologue_predeclared_targets.tsv", sep="\t", index=False)
pd.DataFrame(qa).to_csv(f"{OUT}/orthologue_mapping_QA.tsv", sep="\t", index=False)
pd.DataFrame(attr).to_csv(f"{OUT}/orthologue_mapping_attrition.tsv", sep="\t", index=False)
json.dump(prov, open(f"{OUT}/orthologue_source_provenance.json", "w"), indent=2)
log("ORTHOLOGUE_MAPPING_DONE")
print(pd.DataFrame(tg).to_string(index=False))
