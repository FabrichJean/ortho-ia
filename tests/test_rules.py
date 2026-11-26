"""Tests des règles et des générateurs. Les tests qui ont besoin des poids sont ignorés s'ils sont absents.

    python -m unittest discover -s tests -v
"""
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ortho import noise, quotidien  # noqa: E402
from ortho.corrector import Corrector, apply_case  # noqa: E402
from ortho.paths import weights_dir  # noqa: E402

HAVE_WEIGHTS = all(os.path.exists(os.path.join(weights_dir(), f)) for f in ("lm.pt", "judge.pt"))


class TestNoise(unittest.TestCase):
    def test_corrupt_is_deterministic_and_consistent(self):
        s = "Après avoir longtemps hésité, elle a décidé d'accepter la proposition qu'on lui avait présentée hier."
        a = noise.corrupt(s, random.Random(7), n=2)
        b = noise.corrupt(s, random.Random(7), n=2)
        self.assertEqual(a, b)
        wrong, edits = a
        self.assertNotEqual(wrong, s)
        words, ws = wrong.split(" "), s.split(" ")
        self.assertEqual(len(words), len(ws))  # les opérations ne touchent qu'un mot, sans changer le nombre de mots
        for idx, right, bad, _kind in edits:
            self.assertIn(bad, words[idx])
            self.assertIn(right, ws[idx])

    def test_apostrophe_break(self):
        ws = "Je n'ai pas vu l'eau, c'est dommage".split(" ")
        random.seed(0)
        edits = noise.apos_break(ws, random.Random(1))
        for _i, right, bad, kind in edits:
            self.assertEqual(kind, "apostrophe")
            self.assertEqual(right.replace("'", ""), bad)

    def test_agree_break_tu(self):
        ws = "Tu vas à la gare".split(" ")
        edits = noise.agree_break(ws, random.Random(0))
        self.assertTrue(all(e[3] == "conjugaison" for e in edits))


class TestQuotidien(unittest.TestCase):
    def test_sentences_are_well_formed(self):
        rng = random.Random(3)
        for _ in range(3000):
            s = quotidien.gen(rng)
            self.assertTrue(s[0].isupper(), s)
            self.assertTrue(s.endswith((".", "?")), s)
            for bad in (" que elle ", " que il ", " que on ", " que ils "):
                self.assertNotIn(bad, s)


class TestRules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = Corrector(load_lm=False)  # règles seules : lexique, pas de modèle de langage

    def test_apply_case(self):
        self.assertEqual(apply_case("Leau", "l'eau"), "L'eau")
        self.assertEqual(apply_case("LEAU", "l'eau"), "L'EAU")

    def test_forced_agreement(self):
        f = self.c.forced
        self.assertEqual(f("tu", "va"), "vas")
        self.assertEqual(f("tu", "peut"), "peux")
        self.assertEqual(f("tu", "fasse"), "fasses")
        self.assertEqual(f("ils", "arrive"), "arrivent")
        self.assertIsNone(f("tu", "es"))      # déjà juste
        self.assertIsNone(f("il", "va"))      # autre sujet
        self.assertIsNone(f("tu", "même"))    # pas un verbe

    def test_apostrophe_candidates(self):
        self.assertEqual(self.c.cands("leau").get("l'eau"), "apostrophe")
        self.assertEqual(self.c.cands("jai").get("j'ai"), "apostrophe")
        # « dune » est un mot valide : « d'une » est proposé comme candidat, c'est le juge qui le refuse en contexte
        # (vérifié avec les poids dans TestWithWeights.test_correct_text_is_untouched)


@unittest.skipUnless(HAVE_WEIGHTS, "poids absents (voir weights/README.md)")
class TestWithWeights(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import ortho
        cls.c = ortho.load()

    def test_fixes(self):
        for wrong, right in [("Ils son partis sans dire au revoir a personne.", "Ils sont partis sans dire au revoir à personne."),
                             ("Je suis alle au marche hier matin.", "Je suis allé au marché hier matin."),
                             ("aujourdh'ui", "aujourd'hui"), ("leau", "l'eau")]:
            self.assertEqual(self.c.correct(wrong)[0], right)

    def test_correct_text_is_untouched(self):
        for s in ["Tu es très gentil, tu as raison.", "Il aime la dune de sable.", "Aujourd'hui il pleut."]:
            self.assertEqual(self.c.correct(s)[0], s)

    def test_pieces_cover_the_sentence(self):
        s = "Aujourdhui, ils son partis a la gare."
        self.c.correct(s)
        orig, _new = self.c.last_pieces
        self.assertEqual("".join(orig), s)

    def test_next_words(self):
        sug, trailing = self.c.next_words("La ville de Paris est ")
        self.assertTrue(trailing)
        self.assertTrue(1 <= len(sug) <= 3)
        self.assertTrue(all(0 < x["p"] <= 1 for x in sug))


if __name__ == "__main__":
    unittest.main()
