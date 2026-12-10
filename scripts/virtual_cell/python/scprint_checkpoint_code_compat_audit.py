#!/usr/bin/env python3
"""Audit whether medium-v1.5.ckpt is architecturally loadable by scPRINT tag 1.6.4.

No source file of scPRINT or torch is modified, and no missing operator is faked.
The audit constructs the model strictly from the checkpoint's own hyper_parameters using the
installed public API and reports every mismatch. Output: results/P0_audit/scprint_compat_audit.tsv
"""
import warnings; warnings.simplefilter("ignore")
import os, inspect, json, datetime
os.environ.setdefault("OMP_NUM_THREADS", "4")
import torch, pandas as pd

P = "/path/to/user-home/ivdd_pipeline/virtual_cell_integration_20260816"
CKPT = f"{P}/environment/checkpoints/medium-v1.5.ckpt"
rows = []
def rec(item, ckpt_side, code_side, ok, note=""):
    rows.append(dict(item=item, checkpoint=str(ckpt_side)[:180], installed_code_1_6_4=str(code_side)[:180],
                     verdict="COMPATIBLE" if ok else "INCOMPATIBLE", note=note))

ck = torch.load(CKPT, map_location="cpu")
hp = dict(ck["hyper_parameters"]); hp.pop("_instantiator", None)
sd = ck["state_dict"]
rec("checkpoint file", f"medium-v1.5.ckpt, lightning {ck.get('pytorch-lightning_version')}, "
    f"epoch {ck.get('epoch')}, step {ck.get('global_step')}", "scPRINT tag 1.6.4 (2025-01-30)", True,
    "provenance only")

from scprint import scPrint
from scprint.model.flash_attn.flashformer import FlashTransformerEncoder as FTE
sig = set(inspect.signature(scPrint.__init__).parameters) - {"self", "flash_attention_kwargs"}
fsig = set(inspect.signature(FTE.__init__).parameters) - {"self"}

# (1) hyper-parameters the installed API cannot accept
extra = {k: hp.pop(k) for k in list(hp) if k not in sig}
label_counts = extra.pop("label_counts")
unknown = {k: v for k, v in extra.items() if k not in fsig}
for k, v in unknown.items():
    rec(f"hyper-parameter `{k}`", f"present (= {v})", "not a parameter of scPrint.__init__ nor "
        "FlashTransformerEncoder.__init__", False, "architecture switch that does not exist in 1.6.4")

# (2) try the strict load and enumerate the state_dict mismatch
FAK = {k: v for k, v in extra.items() if k in fsig}
kw = {k: v for k, v in hp.items() if k in sig}
kw["precpt_gene_emb"] = None; kw["classes"] = label_counts
model = scPrint(**kw, **FAK)
# NB: torch raises on shape conflicts even with strict=False, so the key sets are compared directly.
msd_keys = set(model.state_dict()); ck_keys = set(sd)
class _R: pass
res = _R(); res.missing_keys = sorted(msd_keys - ck_keys); res.unexpected_keys = sorted(ck_keys - msd_keys)
for k in res.missing_keys:
    rec(f"state_dict key `{k}`", "ABSENT", "built by 1.6.4 and left randomly initialised", False,
        "1.6.4 unconditionally builds this module; the checkpoint was trained without it")
for k in res.unexpected_keys:
    rec(f"state_dict key `{k}`", "PRESENT (trained weights)", "no such module in 1.6.4", False,
        "trained weights that 1.6.4 cannot place")
mm = []
msd = model.state_dict()
for k, v in sd.items():
    if k in msd and tuple(msd[k].shape) != tuple(v.shape):
        mm.append(k)
        rec(f"tensor shape `{k}`", tuple(v.shape), tuple(msd[k].shape), False,
            "shape conflict: weights cannot be loaded")
try:
    model.load_state_dict(sd, strict=True); strict_ok = True; err = ""
except Exception as e:
    strict_ok = False; err = str(e).splitlines()[0]
rec("strict load_state_dict", "—", "OK" if strict_ok else f"RuntimeError: {err}", strict_ok)

# (3) which released tag DOES match — decided from repo source, not from guesswork
import subprocess
SRC = f"{P}/environment/scprint_src/scPRINT"
def has(tag, token, path="scprint/model/model.py"):
    r = subprocess.run(["git", "-C", SRC, "grep", "-c", token, tag, "--", path],
                       capture_output=True, text=True)
    return r.returncode == 0
for tag in ["1.6.4", "2.3.1", "2.3.5", "2.3.6", "2.3.7", "2.3.8"]:
    feats = {t: has(tag, t) for t in ["depth_atinput", "cell_specific_blocks"]}
    rec(f"repo tag {tag} supports the checkpoint's architecture switches",
        "checkpoint requires depth_atinput + cell_specific_blocks",
        ", ".join(f"{k}={v}" for k, v in feats.items()), all(feats.values()),
        "COMPATIBLE here means the switches exist, not that the load was executed")

n_bad = sum(r["verdict"] == "INCOMPATIBLE" for r in rows)
verdict = "NOT_EVALUABLE" if n_bad else "GO"
rows.append(dict(item="VERDICT (scPRINT 1.6.4 + medium-v1.5.ckpt)", checkpoint="medium-v1.5.ckpt",
                 installed_code_1_6_4="tag 1.6.4", verdict=verdict,
                 note=f"{n_bad} architectural incompatibilities; the checkpoint was trained with the "
                      f"2.3.x model definition. No source patch or fake operator was used."))
pd.DataFrame(rows).to_csv(f"{P}/results/P0_audit/scprint_compat_audit.tsv", sep="\t", index=False)
json.dump(dict(verdict=verdict, n_incompatibilities=n_bad,
               missing_keys=res.missing_keys, unexpected_keys=res.unexpected_keys,
               shape_mismatches=mm, unknown_hyperparameters=list(unknown),
               timestamp_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")),
          open(f"{P}/results/P0_audit/scprint_compat_audit.json", "w"), indent=2)
print(f"COMPAT_VERDICT {verdict}  ({n_bad} incompatibilities)")
