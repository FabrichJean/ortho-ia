# Poids

Deux fichiers sont attendus ici (ou dans le dossier donné par la variable d'environnement `ORTHO_WEIGHTS`) :

| Fichier | Taille | Contenu |
|---|---|---|
| `lm.pt` | ≈ 118 Mo | modèle de langage français, 29,6 M de paramètres, 20 000 pas sur Wikipédia FR (141 M de tokens) |
| `judge.pt` | ≈ 118 Mo | juge d'orthographe : le modèle de langage affiné sur des paires (texte fautif → texte juste), v4 |

Format : `torch.save({"model": state_dict, "cfg": {...}, "step": n})`, sans état d'optimiseur.

**Ils ne sont pas dans le dépôt Git** (limite de taille des hébergeurs, 100 Mo par fichier sur GitHub). Où les héberger : *à décider* (Hugging Face Hub, version de publication GitHub, ou Git LFS). Licence des poids : voir `docs/DONNEES.md`.

Pour les produire soi-même : `train/train_lm.py` puis `train/train_judge.py`, puis `train/export_weights.py` (voir le README).
Le tokenizer (`ortho/data/tokenizer.json`) et le lexique (`ortho/data/lexicon.json`) sont, eux, dans le dépôt : **les poids dépendent de ce tokenizer exact**.
