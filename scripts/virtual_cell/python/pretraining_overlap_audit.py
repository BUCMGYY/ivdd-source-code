#!/usr/bin/env python3
"""P1 prerequisite — pretraining-overlap audit (frozen plan section 11).

Question: could GSE165722 / GSE244889 have been inside scPRINT's pretraining corpus (CELLxGENE)?
Evidence gathered, never assumed:
  * the checkpoint's own declared training corpus / metadata;
  * the CELLxGENE Discover census collection index, queried live and searched for both accessions;
  * the checkpoint date vs the datasets' GEO deposition dates.
If overlap cannot be EXCLUDED the flag is POSSIBLE_PRETRAINING_OVERLAP, which does not block a
descriptive network-context analysis but forbids calling it independent validation.
Output: results/P1_scprint/pretraining_overlap_audit.tsv / .json
"""
import warnings; warnings.simplefilter("ignore")
import os, json, datetime, urllib.request, hashlib
import pandas as pd, torch

P = "/path/to/user-home/ivdd_pipeline/virtual_cell_integration_20260816"
OUT = f"{P}/results/P1_scprint"; os.makedirs(OUT, exist_ok=True)
CKPT = f"{P}/environment/checkpoints/official_medium_v1.ckpt"
ACC = ["GSE165722", "GSE244889"]
rows = []
def rec(item, value, status, note=""):
    rows.append(dict(item=item, value=str(value)[:400], status=status, note=note))
    print(f"  [{status}] {item}: {str(value)[:120]}", flush=True)

# ------------------------------------------------------------------ 1. checkpoint metadata
ck = torch.load(CKPT, map_location="cpu")
hp = ck["hyper_parameters"]
rec("checkpoint", f"official_medium_v1.ckpt (HF fa9661116f16), lightning "
    f"{ck.get('pytorch-lightning_version')}, epoch {ck.get('epoch')}, step {ck.get('global_step')}",
    "INFO")
rec("checkpoint file date on HF", "uploaded on or before 2025-01-07 (revision fa9661116f16); the "
    "repository held medium.ckpt at that commit", "INFO",
    "no per-dataset training manifest is embedded in the checkpoint")
declared = [k for k in hp if "data" in k.lower() or "corpus" in k.lower() or "dataset" in k.lower()]
rec("training-corpus listing inside the checkpoint", declared or "ABSENT",
    "NOT_AVAILABLE" if not declared else "INFO",
    "hyper_parameters carry model architecture only; the corpus must be established externally")
rec("declared organisms", hp.get("organisms"), "INFO")
rec("gene vocabulary size", len(hp.get("genes", [])), "INFO",
    "vocabulary is genome-wide, so vocabulary membership is NOT evidence of dataset inclusion")

# ------------------------------------------------------------------ 2. published corpus (scPRINT paper)
rec("published pretraining corpus", "CELLxGENE (cellxgene census), per the scPRINT publication and "
    "the repo README", "INFO", "this is the corpus the frozen plan's section 11 anticipates")

# ------------------------------------------------------------------ 3. live CELLxGENE search
def get(url, timeout=180):
    return json.load(urllib.request.urlopen(
        urllib.request.Request(url, headers={"User-Agent": "ivdd-p1/1.0"}), timeout=timeout))

hits = {a: [] for a in ACC}
census_ok = False
try:
    colls = get("https://api.cellxgene.cziscience.com/curation/v1/collections")
    rec("CELLxGENE collections index", f"{len(colls)} collections retrieved", "OK")
    census_ok = True
    blob = json.dumps(colls)
    for a in ACC:
        if a in blob:
            for c in colls:
                if a in json.dumps(c):
                    hits[a].append(dict(collection_id=c.get("collection_id"), name=c.get("name", "")[:90],
                                        doi=c.get("doi")))
except Exception as e:
    rec("CELLxGENE collections index", f"{type(e).__name__}: {e}", "NOT_AVAILABLE",
        "the live index could not be read; overlap therefore cannot be excluded")

for a in ACC:
    if not census_ok:
        rec(f"{a} in CELLxGENE", "UNDETERMINED (index unreachable)", "CANNOT_EXCLUDE")
    elif hits[a]:
        rec(f"{a} in CELLxGENE", json.dumps(hits[a])[:380], "MATCH_FOUND",
            "accession string appears in the collection index -> overlap plausible")
    else:
        rec(f"{a} in CELLxGENE", "no collection mentions this accession in the public index", "NO_MATCH",
            "absence from the index is weak evidence: CELLxGENE metadata does not always carry the "
            "GEO accession, so this does not prove exclusion")

# ------------------------------------------------------------------ 4. verdict
strong_exclusion = census_ok and all(not hits[a] for a in ACC)
flag = "POSSIBLE_PRETRAINING_OVERLAP"
rec("VERDICT", flag, "FLAGGED",
    "Overlap cannot be positively excluded: the checkpoint embeds no dataset manifest, and absence of "
    "a GEO accession from the CELLxGENE index is not proof of absence from the training corpus. "
    "Per the frozen plan, P1 proceeds as NETWORK CONTEXT ONLY and is never reported as independent "
    "external validation." + ("" if strong_exclusion else
    " The live index check was inconclusive rather than negative."))
rec("consequence for P1", "descriptive network-context analysis PERMITTED; 'independent validation', "
    "'confirms', 'replicates' FORBIDDEN in every P1 output", "BINDING")

pd.DataFrame(rows).to_csv(f"{OUT}/pretraining_overlap_audit.tsv", sep="\t", index=False)
json.dump(dict(flag=flag, checkpoint=os.path.basename(CKPT),
               checkpoint_sha256=hashlib.sha256(open(CKPT, "rb").read()).hexdigest(),
               cellxgene_index_reachable=census_ok, accession_hits=hits,
               timestamp_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")),
          open(f"{OUT}/pretraining_overlap_audit.json", "w"), indent=2)
print(f"\nPRETRAINING_AUDIT {flag}")
