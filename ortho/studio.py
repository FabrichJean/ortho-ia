"""Studio : datasets, entraînement, versions, publication — tout est stocké localement dans studio/ (ou $ORTHO_STUDIO).

    studio/datasets/<id>/   meta.json, texts.jsonl, tok/{train,val}_0000.bin
    studio/versions/<id>/   lm.pt, judge.pt, lexicon.json, manifest.json   (id = v1, v2, …)
    studio/jobs/<id>/       job.json, status.json, log.txt, out/
    studio/releases/<id>/   version prête à être publiée (poids + fiche modèle + sommes de contrôle)
    studio/active.json      {"id": "v2"} : version utilisée par la démo

Rien ne quitte la machine : « publier » prépare un dossier de publication, l'envoi sur Internet reste une décision de l'utilisateur.
"""
import datetime
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

import numpy as np

from .paths import DATA, ROOT, weights_dir

STUDIO = os.environ.get("ORTHO_STUDIO") or os.path.join(ROOT, "studio")
WORD = re.compile(r"[A-Za-zÀ-ÿœŒ]+")
MAX_UPLOAD = 150 * 1024 * 1024
MIN_LM_TOKENS = 20_000          # en dessous, le jeu ne suffit pas pour affiner le modèle de langage
SEC_PER_STEP = {"lm": 1.5, "judge": 0.5}  # estimations sur Apple M1 Pro, corrigées par la vitesse réellement mesurée


def p(*a):
    return os.path.join(STUDIO, *a)


def _read(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def _write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"  # nom unique : plusieurs fils/processus peuvent écrire en même temps
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def _link(src, dst):
    """Lien dur si possible (aucune place consommée), sinon copie."""
    if os.path.exists(dst):
        os.remove(dst)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def _size(path):
    return os.path.getsize(path) if os.path.exists(path) else 0


# =============================================================== versions
BASELINE_EVAL = {  # mesures de la version de départ (poids fournis), faites avec eval/bench.py
    "indep2": {"n": 70, "exact": 0.84, "recall": 0.86, "precision": 0.99, "changed": 0.74},
    "clean": {"n": 300, "exact": 0.97, "recall": 0.0, "precision": 0.0, "changed": 0.03},
}


_INIT_LOCK = threading.Lock()


def init():
    """Crée les dossiers et importe la version v1 à partir de weights/ au premier lancement."""
    with _INIT_LOCK:
        _init()


def _init():
    for d in ("datasets", "versions", "jobs", "releases"):
        os.makedirs(p(d), exist_ok=True)
    if list_versions():
        return
    wd = weights_dir()
    if not (os.path.exists(os.path.join(wd, "lm.pt")) and os.path.exists(os.path.join(wd, "judge.pt"))):
        return
    vd = p("versions", "v1")
    os.makedirs(vd, exist_ok=True)
    # Copie (et non lien dur) : la version v1 ne doit jamais partager d'inode
    # avec weights/ ou le lexique vivant, sinon toute écriture dans la version
    # (test, nettoyage) tronquerait les poids réellement utilisés.
    for src in (os.path.join(wd, "lm.pt"), os.path.join(wd, "judge.pt"), os.path.join(DATA, "lexicon.json")):
        shutil.copy2(src, os.path.join(vd, os.path.basename(src)))
    _write(os.path.join(vd, "manifest.json"), {
        "id": "v1", "name": "Version de départ", "parent": None, "created": _now(), "status": "base", "datasets": [],
        "params": {"note": "poids fournis (modèle de langage 20 000 pas sur Wikipédia FR + juge v4)"},
        "eval": BASELINE_EVAL, "eval_note": "mesuré avec eval/bench.py (jeux indep2 et clean)"})
    _write(p("active.json"), {"id": "v1"})


def list_versions():
    out = []
    vd = p("versions")
    if not os.path.isdir(vd):
        return out
    for name in os.listdir(vd):
        m = _read(os.path.join(vd, name, "manifest.json"))
        if m:
            m["size"] = sum(_size(os.path.join(vd, name, f)) for f in ("lm.pt", "judge.pt", "lexicon.json"))
            out.append(m)
    out.sort(key=lambda m: int(m["id"][1:]))
    return out


def get_version(vid):
    return next((v for v in list_versions() if v["id"] == vid), None)


def active_id():
    a = _read(p("active.json"), {})
    return a.get("id") if get_version(a.get("id", "")) else (list_versions() or [{"id": None}])[0]["id"]


def version_dir(vid):
    return p("versions", vid)


def next_version_id():
    ids = [int(v["id"][1:]) for v in list_versions()] or [0]
    return f"v{max(ids) + 1}"


def _delta(a, b):
    return {k: round((a[k] - b[k]) * 100, 1) for k in ("exact", "recall", "precision") if a and b and k in a and k in b}


def compare(vid, other):
    """Écart (en points) de la version vid par rapport à other, sur les jeux communs."""
    v, o = get_version(vid), get_version(other)
    if not v or not o:
        return {}
    out = {}
    for name in v["eval"]:
        if name in o["eval"]:
            d = _delta(v["eval"][name], o["eval"][name])
            d["changed"] = round((v["eval"][name]["changed"] - o["eval"][name]["changed"]) * 100, 1)
            out[name] = d
    return out


def activate(vid, force=False):
    v = get_version(vid)
    if not v:
        raise ValueError("version inconnue")
    cur = active_id()
    if cur and cur != vid and not force:
        d = compare(vid, cur)
        bad = []
        if d.get("indep2", {}).get("exact", 0) < -3:
            bad.append(f"phrases exactes sur indep2 : {d['indep2']['exact']:+.1f} pts")
        if d.get("clean", {}).get("changed", 0) > 3:
            bad.append(f"phrases justes modifiées : {d['clean']['changed']:+.1f} pts")
        if bad:
            raise ValueError("Régression par rapport à la version active (" + " ; ".join(bad) + "). Active-la quand même en forçant.")
    _write(p("active.json"), {"id": vid, "since": _now()})
    return vid


def delete_version(vid):
    v = get_version(vid)
    if not v:
        raise ValueError("version inconnue")
    if v["status"] in ("publiée", "base"):
        raise ValueError("Une version de départ ou publiée est protégée : elle ne se supprime pas.")
    if active_id() == vid:
        raise ValueError("Version active : active d'abord une autre version.")
    shutil.rmtree(version_dir(vid))


def publish(vid, notes=""):
    """Prépare un dossier de publication : poids, tokenizer, lexique, fiche modèle, sommes de contrôle. La version devient immuable."""
    v = get_version(vid)
    if not v:
        raise ValueError("version inconnue")
    if v["status"] == "base":
        raise ValueError("La version de départ est fournie avec le projet : elle n'a pas à être publiée.")
    rd = p("releases", vid)
    os.makedirs(rd, exist_ok=True)
    vd = version_dir(vid)
    for f in ("lm.pt", "judge.pt", "lexicon.json"):
        _link(os.path.join(vd, f), os.path.join(rd, f))
    _link(os.path.join(DATA, "tokenizer.json"), os.path.join(rd, "tokenizer.json"))
    sums = []
    for f in ("lm.pt", "judge.pt", "lexicon.json", "tokenizer.json"):
        h = hashlib.sha256()
        with open(os.path.join(rd, f), "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        sums.append(f"{h.hexdigest()}  {f}")
    with open(os.path.join(rd, "SHA256SUMS"), "w") as f:
        f.write("\n".join(sums) + "\n")
    with open(os.path.join(rd, "MODEL_CARD.md"), "w", encoding="utf-8") as f:
        f.write(_model_card(v, notes))
    m = dict(v)
    m.pop("size", None)
    m.update({"status": "publiée", "published": _now(), "release": rd, "notes": notes})
    _write(os.path.join(vd, "manifest.json"), m)
    return {"path": rd, "files": os.listdir(rd), "sha256": sums}


def _model_card(v, notes):
    def row(name, e):
        if not e:
            return ""
        return f"| {name} | {e['n']} | {e['exact']*100:.0f} % | {e['recall']*100:.0f} % | {e['precision']*100:.0f} % | {e['changed']*100:.0f} % |\n"
    ev = v.get("eval", {})
    def _ds(d):
        if d["kind"] == "pairs":
            return f"- {d['name']} (paires faute → correction, {d.get('docs', '?')} paires)"
        return f"- {d['name']} (texte, {d.get('docs', '?')} textes, {d.get('tokens', 0):,} tokens)".replace(",", " ")
    ds = "\n".join(_ds(d) for d in v.get("datasets", [])) or "- (aucun : version de départ)"
    par = v.get("params", {})
    return f"""# ortho {v['id']} — fiche modèle

Correcteur d'orthographe français et saisie assistée (modèle de langage + juge, 29,6 M de paramètres chacun).

- **Version** : {v['id']} — {v.get('name', '')}
- **Parent** : {v.get('parent') or '—'}
- **Créée le** : {v.get('created', '')}
- **Notes** : {notes or '—'}

## Données utilisées pour cette version
{ds}

## Entraînement
```
{json.dumps(par, ensure_ascii=False, indent=1)}
```

## Évaluation
Mesures avec `eval/bench.py`. Phrase exacte = la sortie égale la référence ; « modifiées » = part de phrases changées (pour un jeu de phrases justes, plus c'est bas mieux c'est).

| Jeu | Phrases | Exactes | Fautes corrigées | Corrections justes | Modifiées |
|---|---|---|---|---|---|
{row('indep2 (écrit à la main)', ev.get('indep2'))}{row('clean (phrases justes)', ev.get('clean'))}{row('paires fournies (mises de côté)', ev.get('pairs'))}
## Limites
Petits modèles : grammaire locale seulement, langue familière et noms rares fragiles, suites parfois banales. Les jeux d'évaluation sont petits : les écarts de quelques points ne sont pas significatifs. Voir le README du projet.

## Fichiers
`lm.pt`, `judge.pt`, `lexicon.json`, `tokenizer.json` (les poids dépendent de ce tokenizer exact) ; sommes de contrôle dans `SHA256SUMS`.

## Licence et données
Les poids dérivent de textes Wikipédia (CC BY-SA 3.0 / GFDL) et des jeux de données listés ci-dessus : leur statut doit être vérifié avant redistribution (voir `docs/DONNEES.md`).
"""


# =============================================================== datasets
def _split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def _parse(filename, raw):
    """Retourne (kind, items) : kind 'text' → liste de textes ; 'pairs' → liste de (fautif, juste)."""
    ext = os.path.splitext(filename.lower())[1]
    txt = raw.decode("utf-8", errors="replace").replace("\r\n", "\n").lstrip("﻿")
    objs = None
    if ext in (".jsonl", ".ndjson"):
        objs = []
        for i, line in enumerate(txt.split("\n")):
            if line.strip():
                try:
                    objs.append(json.loads(line))
                except Exception:
                    raise ValueError(f"ligne {i + 1} : JSON invalide")
    elif ext == ".json":
        try:
            objs = json.loads(txt)
        except Exception:
            raise ValueError("fichier JSON invalide")
        if not isinstance(objs, list):
            raise ValueError("le JSON doit être une liste")
    elif ext == ".csv":
        import csv
        import io
        rows = list(csv.reader(io.StringIO(txt)))
        if rows and [c.strip().lower() for c in rows[0]][:2] in (["wrong", "right"], ["faute", "correction"], ["fautif", "juste"]):
            objs = [{"wrong": r[0], "right": r[1]} for r in rows[1:] if len(r) >= 2]
        else:
            raise ValueError("CSV : deux colonnes « wrong,right » (ou « faute,correction ») attendues")
    if objs is not None:
        pairs = [(o.get("wrong") or o.get("faute") or o.get("fautif"), o.get("right") or o.get("correction") or o.get("juste")) for o in objs if isinstance(o, dict)]
        pairs = [(a, b) for a, b in pairs if isinstance(a, str) and isinstance(b, str)]
        if pairs and len(pairs) >= 0.9 * len(objs):
            return "pairs", [(a.strip(), b.strip()) for a, b in pairs if a.strip() and b.strip()]
        texts = []
        for o in objs:
            t = o if isinstance(o, str) else (o.get("text") or o.get("texte") if isinstance(o, dict) else None)
            if isinstance(t, str) and t.strip():
                texts.append(t.strip())
        if not texts:
            raise ValueError("aucun texte trouvé : lignes JSON attendues sous la forme \"texte\", {\"text\": …} ou {\"wrong\": …, \"right\": …}")
        return "text", texts
    if ext not in (".txt", ".md", ""):
        raise ValueError("format non pris en charge : .txt, .md, .jsonl, .json ou .csv")
    # texte brut : un document par paragraphe, les petits paragraphes sont regroupés
    docs, cur = [], ""
    for para in re.split(r"\n\s*\n", txt):
        para = " ".join(para.split())
        if not para:
            continue
        if len(cur) + len(para) < 1500:
            cur = (cur + " " + para).strip()
        else:
            if cur:
                docs.append(cur)
            cur = para
    if cur:
        docs.append(cur)
    return "text", docs


def add_dataset(filename, raw, name=None):
    if len(raw) > MAX_UPLOAD:
        raise ValueError(f"fichier trop gros (max {MAX_UPLOAD // 1024 // 1024} Mo)")
    if not raw.strip():
        raise ValueError("fichier vide")
    kind, items = _parse(filename, raw)
    ids = [int(x[2:]) for x in os.listdir(p("datasets")) if x.startswith("ds") and x[2:].isdigit()] if os.path.isdir(p("datasets")) else []
    did = f"ds{max(ids or [0]) + 1}"
    dd = p("datasets", did)
    os.makedirs(os.path.join(dd, "tok"), exist_ok=True)
    meta = {"id": did, "name": (name or os.path.splitext(os.path.basename(filename))[0])[:60] or did, "file": os.path.basename(filename), "kind": kind,
            "created": _now(), "bytes": len(raw), "warnings": []}
    if kind == "pairs":
        pairs = list(dict.fromkeys(items))
        ident = sum(1 for a, b in pairs if a == b)
        if len(pairs) < 5:
            shutil.rmtree(dd)
            raise ValueError("au moins 5 paires sont nécessaires")
        with open(os.path.join(dd, "texts.jsonl"), "w", encoding="utf-8") as f:
            for a, b in pairs:
                f.write(json.dumps({"wrong": a, "right": b}, ensure_ascii=False) + "\n")
        meta.update({"docs": len(pairs), "pairs": len(pairs), "identical": ident, "tokens": 0, "usable_lm": False,
                     "sample": [{"wrong": a, "right": b} for a, b in pairs[:3]]})
        if ident > 0.5 * len(pairs):
            meta["warnings"].append(f"{ident} paires sur {len(pairs)} sont déjà justes (fautif = juste).")
    else:
        texts = []
        seen = set()
        for t in items:
            t = " ".join(t.split())
            letters = sum(c.isalpha() for c in t)
            if len(t) < 40 or letters / max(len(t), 1) < 0.6 or t in seen:
                continue
            seen.add(t)
            texts.append(t)
        if len(texts) < 3:
            shutil.rmtree(dd)
            raise ValueError("trop peu de texte exploitable (au moins 3 textes de 40 caractères, composés surtout de lettres)")
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(os.path.join(DATA, "tokenizer.json"))
        eot = tok.token_to_id("<|endoftext|>")
        tr, va = [], []
        ntok = 0
        for i in range(0, len(texts), 1000):
            for j, e in enumerate(tok.encode_batch(texts[i:i + 1000])):
                arr = np.array(e.ids + [eot], dtype=np.uint16)
                ntok += len(arr)
                (va if (len(texts) >= 20 and (i + j) % 20 == 0) else tr).append(arr)
        for name_, arrs in (("train", tr), ("val", va)):
            if arrs:
                np.concatenate(arrs).tofile(os.path.join(dd, "tok", f"{name_}_0000.bin"))
        with open(os.path.join(dd, "texts.jsonl"), "w", encoding="utf-8") as f:
            for t in texts:
                f.write(json.dumps(t, ensure_ascii=False) + "\n")
        lex = _lexicon()
        words = [w.lower() for t in texts for w in WORD.findall(t)]
        known = sum(1 for w in words if lex.get(w, 0) >= 3)
        unk = {}
        for w in words:
            if lex.get(w, 0) < 3:
                unk[w] = unk.get(w, 0) + 1
        top = sorted(unk.items(), key=lambda x: -x[1])[:10]
        meta.update({"docs": len(texts), "chars": sum(len(t) for t in texts), "words": len(words), "tokens": ntok, "usable_lm": ntok >= MIN_LM_TOKENS,
                     "known_ratio": round(known / max(len(words), 1), 3), "unknown_top": [w for w, _ in top], "sample": [t[:220] for t in texts[:3]]})
        if ntok < MIN_LM_TOKENS:
            meta["warnings"].append(f"Petit jeu ({ntok:,} tokens, minimum {MIN_LM_TOKENS:,}) : il enrichira le lexique et le juge, pas le modèle de langage.".replace(",", " "))
        if meta["known_ratio"] < 0.85:
            meta["warnings"].append(f"Seulement {meta['known_ratio']*100:.0f} % des mots sont connus du lexique : texte peu français, bruité ou très technique ?")
        dropped = len(items) - len(texts)
        if dropped > 0:
            meta["warnings"].append(f"{dropped} texte(s) ignoré(s) (trop courts, trop peu de lettres ou doublons).")
    _write(os.path.join(dd, "meta.json"), meta)
    return meta


_LEX = {"d": None}


def _lexicon():
    if _LEX["d"] is None:
        with open(os.path.join(DATA, "lexicon.json"), encoding="utf-8") as f:
            _LEX["d"] = json.load(f)
    return _LEX["d"]


def list_datasets():
    out = []
    d = p("datasets")
    if os.path.isdir(d):
        for name in os.listdir(d):
            m = _read(os.path.join(d, name, "meta.json"))
            if m:
                out.append(m)
    out.sort(key=lambda m: int(m["id"][2:]))
    return out


def delete_dataset(did):
    m = next((d for d in list_datasets() if d["id"] == did), None)
    if not m:
        raise ValueError("dataset inconnu")
    st = job_status()
    if st and st.get("state") == "running" and did in st.get("config", {}).get("datasets", []):
        raise ValueError("Ce dataset est utilisé par l'entraînement en cours.")
    shutil.rmtree(p("datasets", did))


# =============================================================== entraînement (jobs)
def estimate(datasets, intensity="standard", opts=None):
    """Étapes et durée estimée pour la configuration donnée.

    Intensités : leger (0,5×), standard (1×), approfondi (2×), long (12× —
    entraînement long pour corriger les fautes que le juge court n'attrape pas,
    p. ex. la restauration des accents sur les mots fréquents).
    """
    opts = opts or {}
    ds = [d for d in list_datasets() if d["id"] in datasets]
    toks = sum(d.get("tokens", 0) for d in ds if d["kind"] == "text" and d.get("usable_lm"))
    mult = {"leger": 0.5, "standard": 1.0, "approfondi": 2.0, "long": 12.0}.get(intensity, 1.0)
    lm = 0
    if opts.get("lm", True) and toks:
        lm = int(max(50, min(1500, 3 * toks / 16384)) * mult)
    judge = int(800 * mult) if opts.get("judge", True) else 0
    sec = lm * SEC_PER_STEP["lm"] + judge * SEC_PER_STEP["judge"] + 150 + 15
    return {"lm_steps": lm, "judge_steps": judge, "seconds": int(sec), "tokens": toks}


def other_training_running():
    """Un autre entraînement (hors Studio) occupe-t-il la machine ?"""
    try:
        out = subprocess.run(["pgrep", "-f", r"train(_lm|_judge)?\.py"], capture_output=True, text=True).stdout.split()
    except Exception:
        return False
    st = job_status()
    mine = st.get("pid") if st and st.get("state") == "running" else None
    for pid in out:
        if mine and _is_child(int(pid), mine):
            continue
        return True
    return False


def _is_child(pid, root):
    try:
        while pid > 1:
            if pid == root:
                return True
            pid = int(subprocess.run(["ps", "-o", "ppid=", "-p", str(pid)], capture_output=True, text=True).stdout.strip() or 0)
    except Exception:
        pass
    return False


def job_status():
    jobs = p("jobs")
    if not os.path.isdir(jobs):
        return None
    ids = sorted((x for x in os.listdir(jobs) if x.startswith("j") and x[1:].isdigit()), key=lambda x: int(x[1:]))
    if not ids:
        return None
    jid = ids[-1]
    st = _read(os.path.join(jobs, jid, "status.json"))
    if st is None:
        return None
    if st.get("state") == "running":
        pid = st.get("pid")
        alive = False
        if pid:
            try:
                os.kill(pid, 0)
                alive = True
            except OSError:
                alive = False
        if not alive:
            st["state"] = "interrompu"
            st["error"] = st.get("error") or "le processus s'est arrêté sans terminer (arrêt de la machine ?)"
            _write(os.path.join(jobs, jid, "status.json"), st)
    lp = os.path.join(jobs, jid, "log.txt")
    st["log"] = open(lp, encoding="utf-8", errors="replace").read()[-1800:] if os.path.exists(lp) else ""
    return st


def start_job(datasets, base, intensity="standard", opts=None, name=""):
    st = job_status()
    if st and st.get("state") == "running":
        raise ValueError("Un entraînement est déjà en cours.")
    if not get_version(base):
        raise ValueError("version de départ inconnue")
    all_ds = {d["id"]: d for d in list_datasets()}
    sel = [all_ds[i] for i in datasets if i in all_ds]
    if not sel:
        raise ValueError("Choisis au moins un dataset.")
    opts = {"lm": True, "judge": True, "lexicon": True, "holdout": True, **(opts or {})}
    est = estimate([d["id"] for d in sel], intensity, opts)
    if est["lm_steps"] == 0 and est["judge_steps"] == 0 and not opts.get("lexicon"):
        raise ValueError("Rien à entraîner avec cette configuration.")
    ids = [int(x[1:]) for x in os.listdir(p("jobs")) if x.startswith("j") and x[1:].isdigit()] if os.path.isdir(p("jobs")) else []
    jid = f"j{max(ids or [0]) + 1}"
    jd = p("jobs", jid)
    os.makedirs(jd, exist_ok=True)
    cfg = {"id": jid, "datasets": [d["id"] for d in sel], "base": base, "intensity": intensity, "opts": opts, "name": name.strip()[:60],
           "lm_steps": est["lm_steps"], "judge_steps": est["judge_steps"], "created": _now()}
    _write(os.path.join(jd, "job.json"), cfg)
    _write(os.path.join(jd, "status.json"), {"id": jid, "state": "running", "config": cfg, "stages": [], "pct": 0, "eta_s": est["seconds"], "started": _now()})
    log = open(os.path.join(jd, "log.txt"), "w", encoding="utf-8")
    proc = subprocess.Popen([sys.executable, "-u", os.path.join(ROOT, "train", "pipeline.py"), "--job", jid], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True, env={**os.environ, "ORTHO_STUDIO": STUDIO})
    st = _read(os.path.join(jd, "status.json"))
    st["pid"] = proc.pid
    _write(os.path.join(jd, "status.json"), st)
    return st


def stop_job():
    st = job_status()
    if not st or st.get("state") != "running":
        raise ValueError("Aucun entraînement en cours.")
    try:
        os.killpg(st["pid"], signal.SIGTERM)
    except OSError:
        pass
    for _ in range(40):
        time.sleep(0.25)
        s2 = _read(p("jobs", st["id"], "status.json"))
        if s2 and s2.get("state") != "running":
            break
    else:
        s2 = _read(p("jobs", st["id"], "status.json")) or st
        s2["state"] = "arrêté"
        _write(p("jobs", st["id"], "status.json"), s2)
    return job_status()


def state():
    init()
    return {"datasets": list_datasets(), "versions": list_versions(), "active": active_id(), "job": job_status(),
            "busy_other": other_training_running(), "min_lm_tokens": MIN_LM_TOKENS}
