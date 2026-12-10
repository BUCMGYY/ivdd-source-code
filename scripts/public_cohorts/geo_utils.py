"""
Robust GEO series-matrix downloader + probe->symbol collapse (Windows-safe).
Bypasses GEOparse's flaky Windows downloader: pulls series-matrix and GPL
annotation directly via urllib, parses with pandas.

Per accession -> <out>/<ACC>/:
  <ACC>_expr_symbol.csv   gene x sample (log2, probe-collapsed)
  <ACC>_meta.csv          sample x (title, source, char_*)
  <ACC>_expr_probe.csv    raw probe x sample
"""
import os, gzip, io, re, sys, urllib.request
import numpy as np
import pandas as pd

UA = {"User-Agent": "Mozilla/5.0"}
FTP = "https://ftp.ncbi.nlm.nih.gov/geo"


def _stub(acc):
    # GSE70362 -> GSE70nnn ; GPL570 -> GPLnnn ; GPL17810 -> GPL17nnn
    m = re.match(r"([A-Za-z]+)(\d+)", acc)
    pre, num = m.group(1), m.group(2)
    if len(num) <= 3:
        return f"{pre}nnn"
    return f"{pre}{num[:-3]}nnn"


def _get(url, timeout=180):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _download(url, dest, timeout=300):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    data = _get(url, timeout)
    with open(dest, "wb") as f:
        f.write(data)
    return dest


def list_matrix_files(acc):
    base = f"{FTP}/series/{_stub(acc)}/{acc}/matrix/"
    html = _get(base).decode("utf-8", "ignore")
    files = sorted(set(re.findall(r'href="([^"]*_series_matrix\.txt\.gz)"', html)))
    files = [f.split("/")[-1] for f in files]
    return base, files


def parse_series_matrix(path):
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()
    meta = {"geo": [], "title": [], "source": []}
    chars = []  # list of lists (one per !Sample_characteristics_ch1 row)
    table_start = None
    for i, ln in enumerate(lines):
        if ln.startswith("!Sample_geo_accession"):
            meta["geo"] = _split(ln)
        elif ln.startswith("!Sample_title"):
            meta["title"] = _split(ln)
        elif ln.startswith("!Sample_source_name_ch1"):
            meta["source"] = _split(ln)
        elif ln.startswith("!Sample_characteristics_ch1"):
            chars.append(_split(ln))
        elif ln.startswith("!series_matrix_table_begin"):
            table_start = i + 1
            break
    # expression table
    tbl = "".join(lines[table_start:])
    tbl = tbl.split("!series_matrix_table_end")[0]
    expr = pd.read_csv(io.StringIO(tbl), sep="\t", index_col=0)
    expr.columns = [c.strip('"') for c in expr.columns]
    expr.index = [str(x).strip('"') for x in expr.index]
    # build meta df keyed by GSM
    gsms = meta["geo"]
    md = pd.DataFrame(index=gsms)
    if meta["title"]:
        md["title"] = meta["title"][:len(gsms)]
    if meta["source"]:
        md["source"] = meta["source"][:len(gsms)]
    for j, row in enumerate(chars):
        md[f"char_{j}"] = row[:len(gsms)]
    # align expr columns to gsms
    expr = expr[[g for g in gsms if g in expr.columns]]
    plat = None
    for ln in lines:
        if ln.startswith("!Series_platform_id") or ln.startswith("!Sample_platform_id"):
            plat = _split(ln)[0]
            break
    return expr, md, plat


def _split(line):
    parts = line.rstrip("\n").split("\t")[1:]
    return [p.strip().strip('"') for p in parts]


_CACHE = os.environ.get("IVDD_CACHE", "./ivdd_pipeline/genesets")
_ENTREZ2SYM = None


def _gene_info_map():
    """Cached NCBI GeneID(str) -> official Symbol for Homo sapiens."""
    global _ENTREZ2SYM
    if _ENTREZ2SYM is not None:
        return _ENTREZ2SYM
    dest = os.path.join(_CACHE, "Homo_sapiens.gene_info.gz")
    url = "https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/Homo_sapiens.gene_info.gz"
    _download(url, dest, timeout=300)
    gi = pd.read_csv(dest, sep="\t", usecols=["GeneID", "Symbol"], dtype=str)
    _ENTREZ2SYM = dict(zip(gi["GeneID"].astype(str), gi["Symbol"]))
    return _ENTREZ2SYM


def _find_entrez_col(ann):
    for c in ["ENTREZ_GENE_ID", "Entrez_Gene_ID", "Entrez Gene ID", "GENE",
              "GeneID", "Gene ID", "ENTREZ_GENE"]:
        if c in ann.columns:
            return c
    for c in ann.columns:
        if re.search(r"entrez", str(c), re.I):
            return c
    return None


def get_gpl_symbol_map(gpl, workdir):
    """Return Series probe_id -> gene symbol. Tries annot.gz then soft.gz,
    using a Gene-Symbol column if present, else mapping Entrez->Symbol."""
    stub = _stub(gpl)
    for sub, fn in [("annot", f"{gpl}.annot.gz"),
                    ("soft", f"{gpl}_family.soft.gz"),
                    ("soft", f"{gpl}.soft.gz")]:
        url = f"{FTP}/platforms/{stub}/{gpl}/{sub}/{fn}"
        dest = os.path.join(workdir, fn)
        try:
            _download(url, dest)
        except Exception:
            continue
        try:
            ann = _parse_gpl_table(dest)
        except Exception as e:
            print(f"  parse {fn} failed: {e}")
            continue
        idcol = ann.columns[0]
        ann[idcol] = ann[idcol].astype(str)
        symcol = _find_symbol_col(ann)
        if symcol is not None:
            s = ann.set_index(idcol)[symcol].map(_clean_symbol)
            return s.dropna()
        ecol = _find_entrez_col(ann)
        if ecol is not None:
            e2s = _gene_info_map()
            eraw = ann.set_index(idcol)[ecol].astype(str).str.split(r"[\s/|;]").str[0]
            enum = pd.to_numeric(eraw, errors="coerce").dropna().astype("int64").astype(str)
            s = enum.map(lambda x: e2s.get(x))
            print(f"  [{gpl}] mapped via Entrez ({ecol}): {s.notna().sum()} probes -> symbol")
            return s.dropna()
        print(f"  [{gpl}] no symbol/entrez col in {list(ann.columns)[:8]}")
    raise RuntimeError(f"could not obtain annotation for {gpl}")


def _parse_gpl_table(path):
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()
    start = None
    for i, ln in enumerate(lines):
        if ln.startswith("!platform_table_begin"):
            start = i + 1
            break
        if ln.startswith("ID\t") and start is None:
            start = i
    if start is None:
        raise RuntimeError("no platform table")
    body = "".join(lines[start:]).split("!platform_table_end")[0]
    ann = pd.read_csv(io.StringIO(body), sep="\t", low_memory=False)
    ann.columns = [str(c) for c in ann.columns]
    return ann


def _find_symbol_col(ann):
    for c in ["Gene symbol", "Gene Symbol", "gene_symbol", "GENE_SYMBOL",
              "Symbol", "GeneSymbol", "ILMN_Gene", "gene symbol", "SYMBOL", "GENE"]:
        if c in ann.columns:
            return c
    for c in ann.columns:
        if re.search(r"gene.?symbol", str(c), re.I):
            return c
    for c in ann.columns:
        if str(c).lower() in ("gene", "symbol") or "gene_assignment" in str(c).lower():
            return c
    return None


def _clean_symbol(x):
    if not isinstance(x, str):
        return None
    if "//" in x:  # Affy gene_assignment
        for p in [p.strip() for p in x.split("//")][1:]:
            if re.match(r"^[A-Za-z0-9][A-Za-z0-9\-\.]*$", p):
                return p.upper()
        return None
    x = x.split("///")[0].split("|")[0].strip()
    if not x or x in ("---", "N/A", "NA"):
        return None
    return x.upper()


def maybe_log2(expr):
    v = expr.values.astype(float)
    if np.nanmax(v) > 50:
        return np.log2(np.clip(expr, 0, None) + 1)
    return expr


def collapse(expr, symmap):
    expr = expr.apply(pd.to_numeric, errors="coerce")
    sym = symmap.reindex(expr.index)
    df = expr.copy()
    df["__s"] = sym.values
    df = df[df["__s"].notna()]
    df["__m"] = df.drop(columns="__s").mean(axis=1)
    df = df.sort_values("__m", ascending=False).drop_duplicates("__s")
    out = df.drop(columns=["__m", "__s"]).set_index(df["__s"])
    out.index.name = "gene"
    return out


def process(acc, outroot):
    outdir = os.path.join(outroot, acc)
    os.makedirs(outdir, exist_ok=True)
    base, files = list_matrix_files(acc)
    print(f"[{acc}] matrix files: {files}", flush=True)
    exprs, metas, plats = [], [], []
    for fn in files:
        dest = os.path.join(outdir, fn)
        _download(base + fn, dest)
        e, m, p = parse_series_matrix(dest)
        exprs.append(e); metas.append(m); plats.append(p)
    expr = pd.concat(exprs, axis=1) if len(exprs) > 1 else exprs[0]
    meta = pd.concat(metas, axis=0)
    expr.to_csv(os.path.join(outdir, f"{acc}_expr_probe.csv"))
    meta.to_csv(os.path.join(outdir, f"{acc}_meta.csv"))
    gpl = plats[0]
    print(f"[{acc}] platform={gpl} probes={expr.shape[0]} samples={expr.shape[1]}", flush=True)
    try:
        symmap = get_gpl_symbol_map(gpl, outdir)
        sym = maybe_log2(collapse(expr, symmap))
        sym.to_csv(os.path.join(outdir, f"{acc}_expr_symbol.csv"))
        print(f"[{acc}] OK symbol matrix: genes={sym.shape[0]} samples={sym.shape[1]}", flush=True)
    except Exception as e:
        print(f"[{acc}] symbol map FAILED: {e}", flush=True)
    print(f"[{acc}] --- sample metadata ---")
    print(meta.to_string())
    return outdir


if __name__ == "__main__":
    accs = sys.argv[1:] or ["GSE70362"]
    outroot = os.environ.get("IVDD_BULK", "./ivdd_pipeline/data/bulk")
    for a in accs:
        try:
            process(a, outroot)
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"[{a}] ERROR: {e}", flush=True)
