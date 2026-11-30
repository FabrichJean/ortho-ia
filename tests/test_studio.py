"""Tests du Studio (datasets, versions, activation, publication) dans un dossier temporaire — aucun poids n'est chargé."""
import json
import os
import sys
import tempfile
import unittest

os.environ["ORTHO_STUDIO"] = tempfile.mkdtemp(prefix="ortho_studio_test_")  # avant l'import du module
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ortho import studio  # noqa: E402

# Si ortho.studio a déjà été importé (par ex. via app.server dans un autre test),
# STUDIO a été figé sur le vrai dossier studio/ : on force le dossier temporaire,
# sans quoi les versions de test écriraient « x » dans les vrais poids (lien dur).
studio.STUDIO = os.environ["ORTHO_STUDIO"]

TEXT = "\n\n".join(" ".join(f"Le chat dort sur le canapé numéro {i} et la maison est calme ce soir. Les enfants jouent dans le jardin avec leurs amis." for i in range(k, k + 3)) for k in range(0, 90, 3))


class TestDatasets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.makedirs(studio.p("datasets"), exist_ok=True)

    def test_text_dataset(self):
        m = studio.add_dataset("exemple.txt", TEXT.encode(), "Mon texte")
        self.assertEqual((m["kind"], m["name"]), ("text", "Mon texte"))
        self.assertGreater(m["tokens"], 0)
        self.assertGreater(m["known_ratio"], 0.8)
        self.assertTrue(os.path.exists(studio.p("datasets", m["id"], "tok", "train_0000.bin")))
        self.assertFalse(m["usable_lm"])  # trop petit pour affiner le modèle de langage
        self.assertTrue(any("Petit jeu" in w for w in m["warnings"]))

    def test_pairs_jsonl_and_csv(self):
        rows = [{"wrong": f"Je suis alle au marche {i}.", "right": f"Je suis allé au marché {i}."} for i in range(6)]
        m = studio.add_dataset("p.jsonl", "\n".join(json.dumps(r, ensure_ascii=False) for r in rows).encode())
        self.assertEqual((m["kind"], m["pairs"]), ("pairs", 6))
        csv = "wrong,right\n" + "\n".join(f"{r['wrong']},{r['right']}" for r in rows)
        self.assertEqual(studio.add_dataset("p.csv", csv.encode())["kind"], "pairs")

    def test_rejections(self):
        for name, raw in (("x.exe", b"abc"), ("vide.txt", b"   "), ("court.jsonl", b'{"wrong":"a","right":"b"}'), ("mauvais.jsonl", b"{pas du json")):
            with self.assertRaises(ValueError, msg=name):
                studio.add_dataset(name, raw)

    def test_estimate(self):
        m = studio.add_dataset("e.txt", TEXT.encode())
        e = studio.estimate([m["id"]], "standard")
        self.assertEqual(e["lm_steps"], 0)       # jeu trop petit pour le modèle de langage
        self.assertEqual(e["judge_steps"], 800)
        self.assertGreater(studio.estimate([m["id"]], "approfondi")["judge_steps"], 800)
        self.assertGreater(studio.estimate([m["id"]], "long")["judge_steps"], 8000)


class TestVersions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def mk(vid, status, exact, changed, parent=None):
            d = studio.version_dir(vid)
            os.makedirs(d, exist_ok=True)
            for f in ("lm.pt", "judge.pt", "lexicon.json"):
                with open(os.path.join(d, f), "w") as fh:
                    fh.write("x")
            ev = {"indep2": {"n": 70, "exact": exact, "recall": 0.8, "precision": 0.9, "changed": 0.7}, "clean": {"n": 300, "exact": 1 - changed, "recall": 0, "precision": 0, "changed": changed}}
            studio._write(os.path.join(d, "manifest.json"), {"id": vid, "name": vid, "parent": parent, "created": "2026-01-01T00:00:00", "status": status, "datasets": [], "params": {}, "eval": ev})
        mk("v1", "base", 0.84, 0.03)
        mk("v2", "candidat", 0.70, 0.03, "v1")     # régression nette sur les phrases exactes
        mk("v3", "candidat", 0.86, 0.04, "v1")
        studio._write(studio.p("active.json"), {"id": "v1"})

    def test_activation_guard(self):
        with self.assertRaises(ValueError):
            studio.activate("v2")                   # −14 pts : refusé
        studio.activate("v2", force=True)           # forcé : accepté
        self.assertEqual(studio.active_id(), "v2")
        studio.activate("v3")                       # +16 pts depuis v2 : accepté
        self.assertEqual(studio.active_id(), "v3")

    def test_compare(self):
        d = studio.compare("v3", "v1")
        self.assertEqual(d["indep2"]["exact"], 2.0)
        self.assertEqual(d["clean"]["changed"], 1.0)

    def test_publish_and_protections(self):
        r = studio.publish("v3", "notes de test")
        for f in ("lm.pt", "judge.pt", "lexicon.json", "tokenizer.json", "MODEL_CARD.md", "SHA256SUMS"):
            self.assertTrue(os.path.exists(os.path.join(r["path"], f)), f)
        self.assertEqual(studio.get_version("v3")["status"], "publiée")
        with self.assertRaises(ValueError):
            studio.delete_version("v3")             # publiée : protégée
        with self.assertRaises(ValueError):
            studio.delete_version("v1")             # départ : protégée
        with self.assertRaises(ValueError):
            studio.publish("v1")
        studio.activate("v1", force=True)
        studio.delete_version("v2")                 # candidate non active : supprimable
        self.assertIsNone(studio.get_version("v2"))


if __name__ == "__main__":
    unittest.main()
