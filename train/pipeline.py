"""Pipeline d'entraînement du Studio : datasets → modèle de langage → lexique → juge → évaluation → nouvelle version.

    python train/pipeline.py --job j1        (lancé par le Studio ; la configuration est dans studio/jobs/j1/job.json)

Étapes : préparer · modèle de langage (affinage) · lexique · juge d'orthographe · évaluer. La progression est écrite dans
studio/jobs/<id>/status.json (lue par l'interface). À la fin, la version candidate est enregistrée dans studio/versions/.
"""
import argparse
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "eval"))
os.chdir(ROOT)
from ortho import studio  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--job", required=True)
args = ap.parse_args()
JD = studio.p("jobs", args.job)
CFG = studio._read(os.path.join(JD, "job.json"))
OUT = os.path.join(JD, "out")
os.makedirs(OUT, exist_ok=True)
STAGES = [("prepare", "Préparer les données"), ("lm", "Modèle de langage"), ("lexicon", "Lexique"), ("judge", "Juge d'orthographe"), ("eval", "Évaluer")]
EST = {"prepare": 15, "lm": CFG["lm_steps"] * studio.SEC_PER_STEP["lm"], "lexicon": 5, "judge": CFG["judge_steps"] * studio.SEC_PER_STEP["judge"], "eval": 150}
TOTAL_EST = sum(EST.values()) or 1
ST = {"id": CFG["id"], "state": "running", "config": CFG, "pid": os.getpid(), "started": studio._now(), "pct": 0, "eta_s": int(TOTAL_EST),
      "stages": [{"key": k, "label": l, "state": "pending", "pct": 0, "detail": ""} for k, l in STAGES], "curves": {"lm": [], "judge": []}, "val_ppl": None}
_last_save = [0.0]
CHILD = [None]


def stage(key):
    return next(s for s in ST["stages"] if s["key"] == key)


def save(force=False):
    if not force and time.time() - _last_save[0] < 1.5:
        return
    _last_save[0] = time.time()
    done = 0.0
    remaining = 0.0
    for s in ST["stages"]:
        e = EST[s["key"]]
        if s["state"] in ("done", "skipped"):
            continue
        remaining += e * (1 - s["pct"] / 100)
    done = TOTAL_EST - remaining
    ST["pct"] = max(0, min(99, round(done / TOTAL_EST * 100, 1))) if ST["state"] == "running" else ST["pct"]
    ST["eta_s"] = int(remaining)
    studio._write(os.path.join(JD, "status.json"), ST)


def log(msg):
    print(msg, flush=True)


def finish(state, error=None, version=None):
    ST["state"] = state
    ST["error"] = error
    ST["version"] = version
    ST["finished"] = studio._now()
    if state == "done":
        ST["pct"], ST["eta_s"] = 100, 0
    save(True)


def on_term(*_):
    if CHILD[0] and CHILD[0].poll() is None:
        CHILD[0].terminate()
        try:
            CHILD[0].wait(5)
        except Exception:
            CHILD[0].kill()
    for s in ST["stages"]:
        if s["state"] == "running":
            s["state"] = "stopped"
    finish("arrêté", "arrêté par l'utilisateur")
    os._exit(0)


signal.signal(signal.SIGTERM, on_term)


def run(cmd, key, tag, steps, curve):
    """Lance un script d'entraînement et suit sa progression à partir de ses lignes « [tag] étape X/Y · loss L · Ts »."""
    st = stage(key)
    st["state"], st["pct"] = "running", 0
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    CHILD[0] = p
    rx = re.compile(r"\[%s\] étape\s+(\d+)/\d+ · loss ([\d.]+) · (\d+)s" % re.escape(tag))
    t0 = time.time()
    for line in p.stdout:
        if "Warning" in line or not line.strip():
            continue
        m = rx.search(line)
        if m:
            step, loss, el = int(m.group(1)), float(m.group(2)), int(m.group(3))
            st["pct"] = min(99, step / max(steps, 1) * 100)
            st["detail"] = f"étape {step:,} / {steps:,} · perte {loss:.3f}".replace(",", " ")
            ST["curves"][curve].append([step, round(loss, 4)])
            if len(ST["curves"][curve]) > 400:
                ST["curves"][curve] = ST["curves"][curve][::2]
            if step >= 40 and el > 0:  # vitesse réellement mesurée : remplace l'estimation
                EST[key] = steps * el / step
        v = re.search(r"val loss ([\d.]+) \(ppl ([\d.]+)\)", line)
        if v and key == "lm":
            ST["val_ppl"] = float(v.group(2))
        log(line.rstrip())
        save()
    rc = p.wait()
    CHILD[0] = None
    if rc != 0:
        raise RuntimeError(f"{os.path.basename(cmd[2] if cmd[1] == '-u' else cmd[1])} a échoué (code {rc})")
    st["state"], st["pct"] = "done", 100
    save(True)


def export(src, dst):
    import torch
    ck = torch.load(src, map_location="cpu")
    torch.save({"model": ck["model"], "cfg": ck["cfg"], "step": ck.get("step")}, dst)


def main():
    py = sys.executable
    base = studio.version_dir(CFG["base"])
    dsm = {d["id"]: d for d in studio.list_datasets()}
    sel = [dsm[i] for i in CFG["datasets"] if i in dsm]
    opts = CFG["opts"]
    save(True)

    # ---------------- préparer
    s = stage("prepare")
    s["state"] = "running"
    sents, pairs = [], []
    tokdir = os.path.join(JD, "tok")
    os.makedirs(tokdir, exist_ok=True)
    for d in sel:
        dd = studio.p("datasets", d["id"])
        rows = [json.loads(l) for l in open(os.path.join(dd, "texts.jsonl"), encoding="utf-8") if l.strip()]
        if d["kind"] == "pairs":
            pairs += [(r["wrong"], r["right"]) for r in rows]
        else:
            for t in rows:
                for sent in studio._split_sentences(t):
                    n = len(sent.split())
                    if 5 <= n <= 35 and 25 <= len(sent) <= 300 and sum(c.isalpha() for c in sent) / len(sent) > 0.7 and not re.search(r"[{}|=<>\[\]]", sent):
                        sents.append(sent)
            for split in ("train", "val"):
                f = os.path.join(dd, "tok", f"{split}_0000.bin")
                if os.path.exists(f):
                    dst = os.path.join(tokdir, f"{split}_{d['id']}_0000.bin")
                    studio._link(f, dst)
    rng = random.Random(0)
    rng.shuffle(sents)
    sents = sents[:300_000]
    rng.shuffle(pairs)
    pairs_eval = []
    if pairs and opts.get("holdout", True):
        k = len(pairs) if len(pairs) < 10 else max(5, len(pairs) // 5)
        pairs_eval, pairs = pairs[:k], pairs[k:]
    for name, rows in (("sentences", sents), ("pairs_train", [{"wrong": a, "right": b} for a, b in pairs]), ("pairs_eval", [{"wrong": a, "right": b} for a, b in pairs_eval])):
        with open(os.path.join(JD, name + ".jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    s["state"], s["pct"], s["detail"] = "done", 100, f"{len(sents):,} phrases · {len(pairs)} paires d'entraînement · {len(pairs_eval)} mises de côté".replace(",", " ")
    log(s["detail"])
    save(True)

    # ---------------- modèle de langage
    lm_out = os.path.join(OUT, "lm.pt")
    has_tok = any(os.path.getsize(os.path.join(tokdir, f)) > 4096 for f in os.listdir(tokdir) if f.startswith("train_"))
    if CFG["lm_steps"] > 0 and has_tok:
        run([py, "-u", "train/train_lm.py", "--preset", "small", "--steps", str(CFG["lm_steps"]), "--init", os.path.join(base, "lm.pt"), "--lr", "1e-4",
             "--out", os.path.join(JD, "lm"), "--tok-dir", tokdir, "--tag", "lm"], "lm", "lm", CFG["lm_steps"], "lm")
        export(os.path.join(JD, "lm", "ckpt.pt"), lm_out)
    else:
        studio._link(os.path.join(base, "lm.pt"), lm_out)
        stage("lm").update(state="skipped", pct=100, detail="inchangé (aucun jeu de texte assez grand)" if CFG["lm_steps"] == 0 else "inchangé")
        save(True)

    # ---------------- lexique
    s = stage("lexicon")
    s["state"] = "running"
    lex = json.load(open(os.path.join(base, "lexicon.json"), encoding="utf-8"))
    if opts.get("lexicon", True):
        added = 0
        for d in sel:
            if d["kind"] != "text":
                continue
            for line in open(os.path.join(studio.p("datasets", d["id"]), "texts.jsonl"), encoding="utf-8"):
                for w in studio.WORD.findall(json.loads(line)):
                    w = w.lower()
                    if lex.get(w, 0) < 3 <= lex.get(w, 0) + 1:
                        added += 1
                    lex[w] = lex.get(w, 0) + 1
        s["detail"] = f"{added} mot(s) nouveau(x) reconnu(s)"
    else:
        s["detail"] = "inchangé"
    json.dump(lex, open(os.path.join(OUT, "lexicon.json"), "w", encoding="utf-8"), ensure_ascii=False)
    s["state"], s["pct"] = "done", 100
    save(True)

    # ---------------- juge
    judge_out = os.path.join(OUT, "judge.pt")
    if CFG["judge_steps"] > 0:
        # Petits jeux : on n'entraîne pas le juge sur quelques dizaines de phrases — on
        # bascule sur le corpus Wikipédia FR local (train/train_judge.py, articles jamais
        # utilisés pour les tests). C'est ce qui rend l'entraînement long réellement utile.
        use_corpus = len(sents) < 5000
        quot = "0.15" if use_corpus else ("0.3" if sents else "1.0")
        cmd = [py, "-u", "train/train_judge.py", "--init", os.path.join(base, "judge.pt"), "--steps", str(CFG["judge_steps"]), "--lr", "8e-5", "--seed", "1",
               "--out", os.path.join(JD, "judge"), "--quot", quot, "--heavy", "0.15", "--multi", "0.1", "--agree", "0.3", "--apos", "0.3"]
        if sents and not use_corpus:
            cmd += ["--sentences", os.path.join(JD, "sentences.jsonl")]
        if pairs:
            cmd += ["--pairs", os.path.join(JD, "pairs_train.jsonl"), "--pairs-frac", "0.35"]
        if use_corpus:
            stage("judge").update(detail="corpus Wikipédia local (jeu trop petit pour affiner seul)")
        run(cmd, "judge", "spell", CFG["judge_steps"], "judge")
        export(os.path.join(JD, "judge", "ckpt.pt"), judge_out)
    else:
        studio._link(os.path.join(base, "judge.pt"), judge_out)
        stage("judge").update(state="skipped", pct=100, detail="inchangé")
        save(True)

    # ---------------- évaluer
    s = stage("eval")
    s["state"] = "running"
    import bench
    import ortho
    c = ortho.load(weights=OUT)
    sets = {"indep2": os.path.join(ROOT, "eval", "data", "indep2_test.jsonl"), "clean": os.path.join(ROOT, "eval", "data", "clean_test.jsonl")}
    if pairs_eval:
        sets["pairs"] = os.path.join(JD, "pairs_eval.jsonl")
    data = {k: [json.loads(l) for l in open(v, encoding="utf-8") if l.strip()] for k, v in sets.items()}
    total = sum(len(v) for v in data.values())
    count = [0]

    def fix(text):
        count[0] += 1
        s["pct"] = count[0] / total * 100
        s["detail"] = f"{count[0]} / {total} phrases"
        save()
        return c.correct(text)[0]

    ev = {}
    for k, rows in data.items():
        r = bench.evaluate(rows, fix)
        ev[k] = {key: (round(r[key], 4) if key != "n" else r[key]) for key in ("n", "exact", "recall", "precision", "changed")}
        log(f"{k}: " + json.dumps(ev[k]))
    s["state"], s["pct"] = "done", 100
    s["detail"] = ""
    save(True)

    # ---------------- enregistrer la version candidate
    vid = studio.next_version_id()
    names = [d["name"] for d in sel]
    manifest = {"id": vid, "name": CFG["name"] or f"{CFG['base']} + {', '.join(names)}"[:70], "parent": CFG["base"], "created": studio._now(), "status": "candidat",
                "datasets": [{"id": d["id"], "name": d["name"], "kind": d["kind"], "docs": d.get("docs"), "tokens": d.get("tokens", 0)} for d in sel],
                "params": {"lm_steps": CFG["lm_steps"], "judge_steps": CFG["judge_steps"], "intensity": CFG["intensity"], "lm_lr": 1e-4, "judge_lr": 8e-5,
                           "options": opts, "phrases_entrainement": len(sents), "paires_entrainement": len(pairs), "paires_evaluation": len(pairs_eval),
                           "val_ppl": ST["val_ppl"], "job": CFG["id"]},
                "eval": ev, "eval_note": "indep2 : 70 phrases écrites à la main ; clean : 300 phrases déjà justes ; paires : mises de côté, jamais apprises"}
    studio._write(os.path.join(OUT, "manifest.json"), manifest)
    os.replace(OUT, studio.version_dir(vid))
    for d in ("lm", "judge"):  # checkpoints intermédiaires : la version contient déjà les poids finaux
        shutil.rmtree(os.path.join(JD, d), ignore_errors=True)
    finish("done", version=vid)
    log(f"version {vid} enregistrée")


try:
    main()
except SystemExit:
    raise
except Exception as e:
    traceback.print_exc()
    for s in ST["stages"]:
        if s["state"] == "running":
            s["state"] = "failed"
    finish("échec", f"{type(e).__name__}: {e}")
    sys.exit(1)
