#!/usr/bin/env python3
"""Inventory official scPRINT checkpoints on HF, at pinned revisions, WITHOUT guessing by name.

HF stores each LFS blob's sha256 as its `oid`, so candidate checkpoints can be identified and
cross-checked against a claimed hash BEFORE downloading hundreds of MB.
Output: results/P0_audit/scprint_ckpt_inventory.tsv
"""
import json, urllib.request, datetime, sys
import pandas as pd

REPO = "jkobject/scPRINT"
FROZEN = "96ff7c5d9e1ad5076e818bde3c38f498c95cd354cc42029d90691b5ba2964ff8"
CLAIMED_V2MEDIUM = "a4cf0753270d4ff451a5dbddadd4c59a53e10e4c3e96a8af0db407ad893c36c5"
OUT = "/path/to/user-home/ivdd_pipeline/virtual_cell_integration_20260816/results/P0_audit"

def get(url, timeout=120):
    req = urllib.request.Request(url, headers={"User-Agent": "ivdd-p1/1.0"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))

# full commit history (paged)
commits, page = [], 0
while True:
    c = get(f"https://huggingface.co/api/models/{REPO}/commits/main?limit=100&p={page}")
    if not c: break
    commits += c; page += 1
    if page > 6: break
print(f"commits fetched: {len(commits)}")
pd.DataFrame([dict(commit=c["id"], date=c.get("date", "")[:19], title=c.get("title", ""))
              for c in commits]).to_csv(f"{OUT}/scprint_hf_commit_history.tsv", sep="\t", index=False)

def blobs(rev):
    d = get(f"https://huggingface.co/api/models/{REPO}/revision/{rev}?blobs=true")
    out = {}
    for f in d.get("siblings", []):
        n = f["rfilename"]
        if not n.endswith(".ckpt"): continue
        lfs = f.get("lfs") or {}
        out[n] = dict(sha256=lfs.get("oid") or lfs.get("sha256") or "",
                      size=int(lfs.get("size") or f.get("size") or 0))
    return out, d.get("sha")

rows = []
# revisions of interest: current main, the 2026-05-05 "update medium", the original v2-medium upload,
# the rename commit, and the last commit before tag 1.6.4 (2025-01-30)
REVS = {"main": "main"}
for c in commits:
    t, cid, dt = c.get("title", ""), c["id"], c.get("date", "")[:10]
    if "Rename v2-medium.ckpt" in t: REVS[f"rename_v2medium@{dt}"] = cid
    if "Upload v2-medium.ckpt" in t: REVS[f"upload_v2medium@{dt}"] = cid
    if "Rename medium.ckpt" in t: REVS[f"rename_medium@{dt}"] = cid
    if t.strip() == "update medium": REVS[f"update_medium@{dt}"] = cid
# last commit at or before the tag-1.6.4 date
pre = [c for c in commits if c.get("date", "")[:10] <= "2025-01-30"]
if pre: REVS[f"pre_tag164@{pre[0].get('date','')[:10]}"] = pre[0]["id"]

for label, rev in REVS.items():
    try:
        b, sha = blobs(rev)
    except Exception as e:
        print(f"  {label}: FAILED {type(e).__name__}"); continue
    for name, info in sorted(b.items()):
        if name.startswith("other_ckpts/"): continue
        rows.append(dict(revision_label=label, revision=rev if rev != "main" else sha,
                         filename=name, size_MB=round(info["size"] / 1e6, 1), sha256=info["sha256"],
                         matches_frozen_medium_v1_5=info["sha256"] == FROZEN,
                         matches_claimed_v2medium=info["sha256"] == CLAIMED_V2MEDIUM))
    print(f"  {label} ({rev[:12]}): {len(b)} ckpt files")

df = pd.DataFrame(rows)
df.to_csv(f"{OUT}/scprint_ckpt_inventory.tsv", sep="\t", index=False)
print(f"\nwrote {OUT}/scprint_ckpt_inventory.tsv ({len(df)} rows)")
print(df[df.matches_frozen_medium_v1_5 | df.matches_claimed_v2medium].to_string(index=False))
