# Poids

Deux fichiers sont attendus ici (ou dans le dossier donné par la variable d'environnement `ORTHO_WEIGHTS`) :

| Fichier | Taille | Contenu |
|---|---|---|
| `lm.pt` | ≈ 118 Mo | modèle de langage français, 29,6 M de paramètres, 20 000 pas sur Wikipédia FR (141 M de tokens) |
| `judge.pt` | ≈ 118 Mo | juge d'orthographe : le modèle de langage affiné sur des paires (texte fautif → texte juste), v4 |

Format : `torch.save({"model": state_dict, "cfg": {...}, "step": n})`, sans état d'optimiseur.

## Téléchargement

Les poids de la version de départ sont disponibles dans le [release v0.1.0](https://github.com/FabrichJean/ortho-ia/releases/tag/v0.1.0) :

- [Télécharger le modèle de langue (`lm.pt`)](https://github.com/FabrichJean/ortho-ia/releases/download/v0.1.0/lm.pt)
- [Télécharger le juge orthographique (`judge.pt`)](https://github.com/FabrichJean/ortho-ia/releases/download/v0.1.0/judge.pt)
- [Télécharger les sommes de contrôle (`SHA256SUMS`)](https://github.com/FabrichJean/ortho-ia/releases/download/v0.1.0/SHA256SUMS)

Place `lm.pt` et `judge.pt` dans ce dossier, ou indique leur dossier avec `ORTHO_WEIGHTS`.

Licence des poids : **CC BY-SA 4.0**. Attribution : « © 2026 Fabrich. Entraîné à partir des données de Wikipédia (wikipedia.org), sous licence CC BY-SA 4.0. » Voir aussi [`docs/DONNEES.md`](../docs/DONNEES.md).

Pour les produire soi-même : `train/train_lm.py` puis `train/train_judge.py`, puis `train/export_weights.py` (voir le README).
Le tokenizer (`ortho/data/tokenizer.json`) et le lexique (`ortho/data/lexicon.json`) sont, eux, dans le dépôt : **les poids dépendent de ce tokenizer exact**.
