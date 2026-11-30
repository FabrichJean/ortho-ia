"""Démo web locale : Orthographe + Saisie assistée.  Aucune dépendance au-delà de la bibliothèque standard et de torch.

    python app/server.py [--port 8800] [--host 127.0.0.1]

Ouvre ensuite http://127.0.0.1:8800/. Le serveur n'écoute que sur la machine locale par défaut : les textes envoyés
ne quittent jamais l'ordinateur.

API (JSON, POST) :
    /api/spell        {"text": "..."}  ->  texte corrigé, découpé en morceaux {o, n, r, g} (original, nouveau, raison, gain)
    /api/spell/check  {"text": "..."}  ->  idem, pour les mots terminés des 800 derniers caractères (saisie assistée)
    /api/spell/next   {"text": "..."}  ->  suites proposées par le modèle de langage

Studio (datasets, entraînement, versions, publication) :
    GET  /api/studio/state                       datasets, versions, version active, entraînement en cours
    POST /api/studio/dataset                     corps = fichier ; en-têtes X-Filename (encodé URL) et X-Name
    POST /api/studio/dataset/delete              {"id"}
    POST /api/studio/estimate                    {"datasets", "intensity", "opts"} -> étapes et durée estimées
    POST /api/studio/train                       {"datasets", "base", "intensity", "opts", "name"}
    POST /api/studio/job/stop
    POST /api/studio/version/{activate,publish,delete}   {"id", "force"?, "notes"?}
"""
import argparse
import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from ortho import studio  # noqa: E402

_lock = threading.Lock()
_engine = {"c": None, "ver": None}
_cache = {}
SENT = re.compile(r"((?<=[.!?])\s+|\n+)")


def engine():
    """Correcteur de la version ACTIVE du Studio ; rechargé automatiquement quand on active une autre version."""
    import ortho
    studio.init()
    vid = studio.active_id()
    if _engine["c"] is None or _engine["ver"] != vid:
        _engine["c"] = None  # libère l'ancien avant de charger le nouveau
        _cache.clear()
        _engine["c"] = ortho.load(weights=studio.version_dir(vid)) if vid else ortho.load()
        _engine["ver"] = vid
    return _engine["c"]


def _part(c, part):
    """Corrige une phrase ; résultat mis en cache (une phrase déjà vue n'est pas recalculée)."""
    hit = _cache.get(part)
    if hit is not None:
        return hit
    _out, changes = c.correct(part)
    orig, new = c.last_pieces
    by = {ch["idx"]: ch for ch in changes}
    items = []
    for i, (o, n) in enumerate(zip(orig, new)):
        ch = by.get(i)
        items.append({"o": o, "n": n if (ch and n != o) else None, "r": ch["reason"] if ch else "", "g": ch["gain"] if ch else 0})
    if len(_cache) > 800:
        _cache.clear()
    _cache[part] = items
    return items


def _raw(s):
    return {"o": s, "n": None, "r": "", "g": 0}


def spell_run(req):
    text = req.get("text") or ""
    if not text.strip():
        raise ValueError("Écris ou colle un texte.")
    if len(text) > 4000:
        raise ValueError("Texte trop long (4 000 caractères maximum).")
    t0 = time.time()
    items, n = [], 0
    with _lock:
        c = engine()
        for part in SENT.split(text):
            if not part:
                continue
            n += 1
            items += [_raw(part)] if (not part.strip() or n > 40) else _part(c, part)
    return {"items": items, "ms": round((time.time() - t0) * 1000), "n_changes": sum(1 for x in items if x["n"] is not None)}


def spell_check(req):
    full = req.get("text") or ""
    t0 = time.time()
    base = max(0, len(full) - 800)
    if base:
        sp = full.find(" ", base)
        base = sp + 1 if sp >= 0 else len(full)
    win = full[base:]
    m = re.search(r"[A-Za-zÀ-ÿœŒ'’-]+$", win)  # le mot en cours de frappe n'est pas vérifié
    head, tail = (win[: m.start()], win[m.start():]) if m else (win, "")
    items = []
    with _lock:
        c = engine()
        for part in SENT.split(head):
            if part:
                items += _part(c, part) if part.strip() else [_raw(part)]
    if tail:
        items.append(_raw(tail))
    return {"base": base, "items": items, "ms": round((time.time() - t0) * 1000)}


def spell_next(req):
    text = (req.get("text") or "")[-1200:]
    t0 = time.time()
    with _lock:
        nxt, trailing = engine().next_words(text)
    return {"next": nxt, "trailing": trailing, "ms": round((time.time() - t0) * 1000)}


def _ok(res=None):
    return {"ok": True, **(res or {})}


def studio_state(_req=None):
    st = studio.state()
    st["engine_version"] = _engine["ver"]
    return st


def studio_dataset_delete(req):
    studio.delete_dataset(req.get("id", ""))
    return _ok()


def studio_estimate(req):
    return studio.estimate(req.get("datasets", []), req.get("intensity", "standard"), req.get("opts"))


def studio_train(req):
    return {"job": studio.start_job(req.get("datasets", []), req.get("base") or studio.active_id(), req.get("intensity", "standard"), req.get("opts"), req.get("name", ""))}


def studio_stop(_req):
    return {"job": studio.stop_job()}


def studio_activate(req):
    studio.activate(req.get("id", ""), bool(req.get("force")))
    return studio_state()


def studio_publish(req):
    res = studio.publish(req.get("id", ""), (req.get("notes") or "")[:500])
    return {**res, **studio_state()}


def studio_delete_version(req):
    studio.delete_version(req.get("id", ""))
    return studio_state()


ROUTES = {"/api/spell": spell_run, "/api/spell/check": spell_check, "/api/spell/next": spell_next,
          "/api/studio/dataset/delete": studio_dataset_delete, "/api/studio/estimate": studio_estimate, "/api/studio/train": studio_train,
          "/api/studio/job/stop": studio_stop, "/api/studio/version/activate": studio_activate, "/api/studio/version/publish": studio_publish,
          "/api/studio/version/delete": studio_delete_version}

SVG_ASSETS = {
    f"/assets/{name}": name for name in (
        "01-upload-folder.svg",
        "02-ai-chip.svg",
        "03-rocket.svg",
        "04-shield-check.svg",
        "05-lightning.svg",
        "06-heart.svg",
        "07-background-arcs.svg",
    )
}

PNG_ASSETS = {
    f"/assets/{name}": name for name in (
        "01-upload-folder.png",
        "02-ai-chip.png",
        "03-rocket.png",
        "04-shield-check.png",
        "05-lightning.png",
        "06-heart.png",
    )
}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype):
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        except ConnectionError:
            pass

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/api/studio/state":
            try:
                res = studio_state()
            except Exception as e:
                res = {"error": str(e)}
            return self._send(200, json.dumps(res, ensure_ascii=False).encode(), "application/json; charset=utf-8")
        if path == "/logo.svg":
            with open(os.path.join(HERE, "logo.svg"), "rb") as f:
                return self._send(200, f.read(), "image/svg+xml; charset=utf-8")
        if path == "/fonts/BradleysPen.ttf":
            with open(os.path.join(HERE, "fonts", "BradleysPen.ttf"), "rb") as f:
                return self._send(200, f.read(), "font/ttf")
        if path in SVG_ASSETS:
            with open(os.path.join(HERE, "assets", SVG_ASSETS[path]), "rb") as f:
                return self._send(200, f.read(), "image/svg+xml; charset=utf-8")
        if path in PNG_ASSETS:
            with open(os.path.join(HERE, "assets", PNG_ASSETS[path]), "rb") as f:
                return self._send(200, f.read(), "image/png")
        if self.path.split("?")[0] in ("/", "/index.html"):
            self._send(200, open(os.path.join(HERE, "index.html"), "rb").read(), "text/html; charset=utf-8")
        else:
            self._send(404, b"introuvable", "text/plain; charset=utf-8")

    def do_POST(self):
        if self.path == "/api/studio/dataset":  # le corps est le fichier lui-même
            try:
                from urllib.parse import unquote
                n = int(self.headers.get("Content-Length", 0))
                if n > studio.MAX_UPLOAD:
                    raise ValueError(f"fichier trop gros (max {studio.MAX_UPLOAD // 1024 // 1024} Mo)")
                raw = self.rfile.read(n)
                def hdr(name, default=""):  # http.server lit les en-têtes en latin-1 : on rétablit l'UTF-8 si besoin
                    v = unquote(self.headers.get(name, default))
                    try:
                        return v.encode("latin-1").decode("utf-8")
                    except (UnicodeEncodeError, UnicodeDecodeError):
                        return v
                meta = studio.add_dataset(hdr("X-Filename", "dataset.txt"), raw, hdr("X-Name") or None)
                res = {"dataset": meta}
            except Exception as e:
                res = {"error": str(e)}
            return self._send(200, json.dumps(res, ensure_ascii=False).encode(), "application/json; charset=utf-8")
        fn = ROUTES.get(self.path)
        if not fn:
            return self._send(404, b"{}", "application/json")
        try:
            n = int(self.headers.get("Content-Length", 0))
            res = fn(json.loads(self.rfile.read(n) or b"{}"))
        except Exception as e:  # message d'erreur lisible côté page
            res = {"error": str(e)}
        self._send(200, json.dumps(res, ensure_ascii=False).encode(), "application/json; charset=utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8800)
    ap.add_argument("--host", default="127.0.0.1", help="127.0.0.1 = local uniquement (recommandé)")
    a = ap.parse_args()

    def warm():  # précharge les modèles pour que la première requête ne soit pas lente
        try:
            with _lock:
                c = engine()
                c.next_words("Bonjour ")
                c.correct("Bonjour a tous")
            print("modèles chargés", flush=True)
        except Exception as e:
            print("chargement des modèles impossible :", e, flush=True)

    threading.Thread(target=warm, daemon=True).start()
    print(f"http://{a.host}:{a.port}/", flush=True)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
