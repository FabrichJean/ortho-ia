# Données et licences

*Ce document décrit l'origine des données ; ce n'est pas un avis juridique. À faire relire avant toute publication des poids.*

| Élément | Origine | Licence indiquée |
|---|---|---|
| Corpus d'entraînement (non redistribué) | Wikipédia en français, dump `20231101.fr` via [`wikimedia/wikipedia`](https://huggingface.co/datasets/wikimedia/wikipedia) | CC BY-SA 3.0 et GFDL (fiche du jeu de données) |
| `ortho/data/lexicon.json` | comptage de mots des articles de ce corpus (hors articles de test) | dérivé de Wikipédia : à qualifier |
| `eval/data/synth_*.jsonl`, `clean_test.jsonl` | phrases tirées d'articles Wikipédia, éventuellement avec fautes injectées | CC BY-SA 3.0 : attribution à Wikipédia et ses contributeurs, partage dans les mêmes conditions |
| `eval/data/indep_test.jsonl`, `indep2_test.jsonl` | phrases rédigées pour le projet (aucun texte tiers) | à choisir par l'auteur |
| `ortho/quotidien.py` | générateur de phrases (tables de conjugaison écrites à la main) | code du projet |
| `ortho/data/tokenizer.json` | BPE appris sur les 20 premiers fichiers du corpus | dérivé du corpus |
| Poids `lm.pt`, `judge.pt` | entraînés sur le corpus ci-dessus | **question ouverte** : les poids d'un modèle entraîné sur du texte CC BY-SA sont-ils soumis au partage dans les mêmes conditions ? Le droit n'est pas fixé ; décider consciemment et l'indiquer clairement |
| Code | ce dépôt | MIT (`LICENSE`) |

## Livres numérisés (optionnel)

`train/fetch_data.py --kind books` sait lire [`PleIAs/French-PD-Books`](https://huggingface.co/datasets/PleIAs/French-PD-Books) (livres du domaine public de la BnF, textes issus de reconnaissance de caractères) et ne garde que les ouvrages publiés entre 1875 et 1950 avec un indicateur OCR ≥ 97. Les numéros de page et les tableaux sont retirés ; les notes de bas de page restent mêlées au texte. **Vérifier la licence de ce jeu de données avant usage** : elle n'a pas été confirmée ici. Ces textes ne servent pas à l'entraînement du juge d'orthographe : le bruit d'OCR lui apprendrait des fautes de numérisation.

## Vie privée

Le correcteur et la démo web fonctionnent hors ligne. Le serveur écoute par défaut sur `127.0.0.1` seulement. Aucun texte saisi n'est journalisé ni transmis.
