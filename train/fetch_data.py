"""Télécharge UN fichier parquet supplémentaire (par blocs, reprenable) et l'extrait en parts data/text/part_NNNN.jsonl.

Usage : python train/fetch_data.py --url URL --name wiki_fr_03 [--kind wiki|books]
Exemple Wikipédia : --url https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.fr/train-00003-of-00017.parquet --name wiki_fr_03
Les nouvelles parts prennent les numéros libres à la suite des parts existantes (aucune part existante n'est touchée).
Le parquet est supprimé après extraction (il peut être retéléchargé) pour économiser le disque.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
import time

import pyarrow.parquet as pq

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(ROOT)
CHUNK = 8 * 1024 * 1024


def total_size(url):
    r = subprocess.run(["curl", "-sIL", "--http1.1", "-m", "20", url], capture_output=True, text=True)
    return max(int(x) for x in re.findall(r"(?im)^content-length:\s*(\d+)", r.stdout))


def download(url, dest):
    total = total_size(url)
    print(f"cible : {total/1e6:.0f} Mo", flush=True)
    while True:
        have = os.path.getsize(dest) if os.path.exists(dest) else 0
        if have >= total:
            return
        end = min(have + CHUNK, total) - 1
        with tempfile.NamedTemporaryFile(dir="data/extra", delete=False) as tmp:
            name = tmp.name
        r = subprocess.run(["curl", "-sL", "--http1.1", "-m", "180", "-r", f"{have}-{end}", "-o", name, "-w", "%{http_code}", url], capture_output=True, text=True)
        got = os.path.getsize(name)
        if r.stdout.strip() == "206" and 0 < got <= end - have + 1:
            with open(dest, "ab") as f, open(name, "rb") as t:
                f.write(t.read())
            print(f"[télécharge] {have + got}/{total} ({(have + got) / total * 100:.0f} %)", flush=True)
        else:
            print(f"bloc raté (http {r.stdout.strip()}, {got} o) — nouvelle tentative", flush=True)
            time.sleep(3)
        os.remove(name)


def next_part():
    ids = [int(re.search(r"part_(\d+)", f).group(1)) for f in glob.glob("data/text/part_*.jsonl")]
    return (max(ids) + 1) if ids else 0


def clean_book(t):
    """Nettoie un livre scanné : numéros de page, lignes vides, césures ; renvoie une liste de passages <= 8000 caractères."""
    lines = []
    for ln in t.split("\n"):
        s = ln.strip()
        if len(s) < 3 or re.fullmatch(r"[\W\d_]*", s):
            continue
        lines.append(s)
    txt = re.sub(r"\s+", " ", " ".join(lines))
    txt = re.sub(r"\s*[—–-]\s?\d{1,4}\s?[—–-]\s*", " ", txt)          # « — 109 — »
    txt = re.sub(r"(\w)- (\w)", r"\1\2", txt) if False else txt       # les césures ne sont pas rejointes : trop risqué (« peut-être »)
    out, cur = [], ""
    for sent in re.split(r"(?<=[.!?»]) ", txt):
        if len(cur) + len(sent) > 8000 and cur:
            out.append(cur)
            cur = ""
        cur += (" " if cur else "") + sent
    if cur:
        out.append(cur)
    good = []
    for c in out:
        letters = sum(ch.isalpha() for ch in c)
        if len(c) >= 400 and letters / len(c) >= 0.78:   # écarte tableaux, index, listes de chiffres
            good.append(c)
    return good


def extract(dest, kind):
    pf = pq.ParquetFile(dest)
    cols = pf.schema_arrow.names
    print("colonnes :", cols, flush=True)
    n = next_part()
    kept = total = books = 0
    if kind == "books":
        buf = []
        for batch in pf.iter_batches(batch_size=20, columns=["complete_text", "ocr", "date"]):
            d = batch.to_pydict()
            for t, ocr, date in zip(d["complete_text"], d["ocr"], d["date"]):
                total += 1
                m = re.search(r"\d{4}", str(date))
                if not t or not m or not (1875 <= int(m.group(0)) <= 1950):
                    continue
                try:
                    if int(float(ocr)) < 97:
                        continue
                except Exception:
                    continue
                books += 1
                buf += clean_book(t)
            while len(buf) >= 1000:
                chunk, buf = buf[:1000], buf[1000:]
                n = _write(chunk, n)
                kept += len(chunk)
            print(f"[livres] {total} lus · {books} gardés · {kept + len(buf)} passages", flush=True)
        if buf:
            n = _write(buf, n)
            kept += len(buf)
        print(f"{books} livres gardés sur {total} · {kept} passages écrits", flush=True)
        return
    col = "text" if "text" in cols else next((c for c in cols if "text" in c.lower()), None)
    if col is None:
        sys.exit("pas de colonne texte")
    for i in range(pf.num_row_groups):
        texts = [t for t in pf.read_row_group(i, columns=[col]).column(col).to_pylist() if t]
        if not texts:
            continue
        n = _write(texts, n)
        kept += len(texts)
        print(f"[extrait] groupe {i + 1}/{pf.num_row_groups} → part_{n - 1:04d} ({len(texts)} textes) · gardés {kept}", flush=True)


def _write(texts, n):
    tmp = f"data/text/.part_{n:04d}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for t in texts:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    os.replace(tmp, f"data/text/part_{n:04d}.jsonl")
    return n + 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--kind", default="wiki")
    ap.add_argument("--download-only", action="store_true")
    ap.add_argument("--keep", action="store_true", help="ne pas supprimer le parquet après extraction")
    a = ap.parse_args()
    os.makedirs("data/extra", exist_ok=True)
    os.makedirs("data/text", exist_ok=True)
    dest = f"data/extra/{a.name}.parquet"
    download(a.url, dest)
    if a.download_only:
        print("TERMINÉ (téléchargement seul)", flush=True)
        sys.exit(0)
    extract(dest, a.kind)
    if not a.keep:
        os.remove(dest)
    print("TERMINÉ", flush=True)
