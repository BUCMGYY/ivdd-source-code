#!/usr/bin/env python3
"""OPTION (1) — time-boxed audit of official checkpoints against UNMODIFIED scPRINT tag 1.6.4.

Candidates are pinned by HF commit revision (never by name on main) and their SHA256 is re-verified
from the downloaded bytes. Compatibility is decided from `state_dict` and `hyper_parameters` only —
a checkpoint's name is never treated as evidence.

Gate (all must hold, per the adjudication):
  1 strict=True load          2 missing_keys == 0        3 unexpected_keys == 0
  4 every tensor shape equal  5 hyper_parameters constructible by 1.6.4 with no unknown switch
  6 gene vocabulary + embedding rows equal                7 no module dropped (label decoders,
    depth encoder, discriminator...)                      8 no layer randomly initialised
  9 CPU path transformer="normal"
Stages 10 (synthetic Preprocessor -> GNInfer) and 11 (same-seed repeat) run only for candidates that
pass 1-9, in scprint_smoke_test.py.

Forbidden and not done: source patching, strict=False masking, dropping tensors, resizing weights,
random-initialising missing modules, substituting scPRINT-2.
"""
import warnings; warnings.simplefilter("ignore")
import os, sys, json, inspect, hashlib, datetime, urllib.request
os.environ.setdefault("OMP_NUM_THREADS", "4")
import torch, pandas as pd

P = "/path/to/user-home/ivdd_pipeline/virtual_cell_integration_20260816"
OUT = f"{P}/results/P0_audit"
CK = f"{P}/environment/checkpoints"
REPO = "jkobject/scPRINT"
torch.set_num_threads(4)

# (label, HF commit revision, filename at that revision, expected sha256, local name)
CANDIDATES = [
    ("medium.ckpt @ pre-1.6.4 (now medium-v1.ckpt)", "fa9661116f16", "medium.ckpt",
     "dfc747706ed7801c78dfcdfe172408d73d4cd5dee44436bce98a916e6a569df0", "official_medium_v1.ckpt"),
    ("small.ckpt @ pre-1.6.4 (now small-v1.ckpt)", "fa9661116f16", "small.ckpt",
     "269bc14be52fd0264631facecef400cd95bb1e03f36c23ff400ba02d7c9cd090", "official_small_v1.ckpt"),
    ("v2-medium.ckpt @ original upload 2025-03-04", "f60c87152e83", "v2-medium.ckpt",
     "a4cf0753270d4ff451a5dbddadd4c59a53e10e4c3e96a8af0db407ad893c36c5", "official_v2_medium_hist.ckpt"),
    ("large.ckpt @ pre-1.6.4 (now large-v1.ckpt)", "fa9661116f16", "large.ckpt",
     "c0c53989dfc0121cb7502652f643b491e43538e5bd616b9334c504ac6be03ef9", "official_large_v1.ckpt"),
]

def log(m): print(f"[{datetime.datetime.now(datetime.timezone.utc):%H:%M:%S}] {m}", flush=True)
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def fetch(rev, fname, dest):
    if os.path.exists(dest): return
    url = f"https://huggingface.co/{REPO}/resolve/{rev}/{fname}"
    log(f"  downloading {fname} @ {rev} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "ivdd-p1/1.0"})
    with urllib.request.urlopen(req, timeout=1800) as r, open(dest + ".part", "wb") as f:
        while True:
            b = r.read(1 << 22)
            if not b: break
            f.write(b)
    os.replace(dest + ".part", dest)

from scprint import scPrint
from scprint.model.flash_attn.flashformer import FlashTransformerEncoder as FTE
SIG = set(inspect.signature(scPrint.__init__).parameters) - {"self", "flash_attention_kwargs"}
FSIG = set(inspect.signature(FTE.__init__).parameters) - {"self"}

rows, verdicts = [], {}
for label, rev, fname, expect_sha, local in CANDIDATES:
    log(f"=== {label} ===")
    dest = f"{CK}/{local}"
    def rec(check, value, ok, note=""):
        rows.append(dict(candidate=label, hf_revision=rev, hf_filename=fname, check=check,
                         value=str(value)[:190], verdict="PASS" if ok else "FAIL", note=note))
    try:
        fetch(rev, fname, dest)
    except Exception as e:
        rec("download", f"{type(e).__name__}: {e}", False, "pinned-revision download failed")
        verdicts[label] = "FAIL"; continue
    got = sha(dest)
    rec("0 SHA256 re-verified from downloaded bytes", got, got == expect_sha,
        f"expected {expect_sha}; the hash is recomputed locally, never trusted from metadata")
    if got != expect_sha:
        verdicts[label] = "FAIL"; continue
    rec("0b file size", f"{os.path.getsize(dest)/1e6:.1f} MB", True)

    ck = torch.load(dest, map_location="cpu")
    hp = dict(ck["hyper_parameters"]); hp.pop("_instantiator", None)
    sd = ck["state_dict"]
    rec("0c provenance", f"lightning {ck.get('pytorch-lightning_version')}, epoch {ck.get('epoch')}, "
        f"step {ck.get('global_step')}", True)

    # ---- check 5: every hyper-parameter must be a real 1.6.4 switch
    extra = {k: v for k, v in hp.items() if k not in SIG}
    lc = extra.pop("label_counts", None)
    unknown = {k: v for k, v in extra.items() if k not in FSIG}
    rec("5 hyper_parameters constructible by 1.6.4", f"unknown switches: {list(unknown) or 'none'}",
        not unknown, "any unknown switch means the checkpoint used a different model definition")
    if unknown:
        verdicts[label] = "FAIL"; log("  FAIL at check 5"); continue

    FAK = {k: v for k, v in extra.items() if k in FSIG}
    kw = {k: v for k, v in hp.items() if k in SIG}
    kw["precpt_gene_emb"] = None          # weights come from the checkpoint itself
    kw["transformer"] = "normal"          # check 9: documented CPU path
    if lc is not None: kw["classes"] = lc
    try:
        model = scPrint(**kw, **FAK)
    except Exception as e:
        rec("construct model (1.6.4, unmodified)", f"{type(e).__name__}: {e}", False)
        verdicts[label] = "FAIL"; continue
    rec("9 CPU path transformer='normal'", "constructed", True)

    msd = model.state_dict()
    missing = sorted(set(msd) - set(sd)); unexpected = sorted(set(sd) - set(msd))
    shape_bad = [k for k in set(sd) & set(msd) if tuple(sd[k].shape) != tuple(msd[k].shape)]
    rec("2 missing_keys == 0", len(missing), len(missing) == 0, "; ".join(missing[:5]))
    rec("3 unexpected_keys == 0", len(unexpected), len(unexpected) == 0, "; ".join(unexpected[:5]))
    rec("4 all tensor shapes equal", f"{len(shape_bad)} mismatched", len(shape_bad) == 0,
        "; ".join(f"{k} {tuple(sd[k].shape)}!={tuple(msd[k].shape)}" for k in shape_bad[:3]))
    rec("7 no module dropped", f"1.6.4 modules {len(msd)} vs checkpoint tensors {len(sd)}",
        len(missing) == 0 and len(unexpected) == 0,
        "label decoders / depth encoder / discriminator must all be accounted for")
    rec("8 no layer randomly initialised", "n/a — guaranteed only if checks 2-4 pass",
        len(missing) == 0 and len(shape_bad) == 0)
    try:
        model.load_state_dict(sd, strict=True); ok1 = True; err = ""
    except Exception as e:
        ok1 = False; err = str(e).splitlines()[0]
    rec("1 strict=True load", "OK" if ok1 else err, ok1)

    gv = len(model.genes)
    emb = sd.get("gene_encoder.embedding.weight")
    rec("6 gene vocabulary == embedding rows",
        f"vocab {gv} vs embedding {tuple(emb.shape) if emb is not None else 'ABSENT'}",
        emb is not None and emb.shape[0] == gv)

    cand_rows = [r for r in rows if r["candidate"] == label]
    verdicts[label] = "PASS" if all(r["verdict"] == "PASS" for r in cand_rows) else "FAIL"
    log(f"  -> {verdicts[label]}")
    del model, ck, sd
    if verdicts[label] == "PASS":
        log("  strictly compatible candidate found; remaining candidates still audited for the record")

df = pd.DataFrame(rows)
df.to_csv(f"{OUT}/scprint_candidate_ckpt_audit.tsv", sep="\t", index=False)
winners = [k for k, v in verdicts.items() if v == "PASS"]
json.dump(dict(verdicts=verdicts, strictly_compatible=winners,
               option="1 (keep tag 1.6.4, find a compatible official checkpoint)",
               result="OPTION_1_SUCCESS" if winners else "OPTION_1_FAILED_ESCALATE_TO_OPTION_2",
               timestamp_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")),
          open(f"{OUT}/scprint_candidate_ckpt_audit.json", "w"), indent=2)
print("\n" + df.to_string(index=False))
print("\nVERDICTS:", json.dumps(verdicts, indent=2, ensure_ascii=False))
print("OPTION_1_SUCCESS" if winners else "OPTION_1_FAILED_ESCALATE_TO_OPTION_2")
