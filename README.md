# Estimation du prix des appartements à Paris (DVF)

![CI](https://github.com/gayayadel/prix-immobilier-paris-dvf/actions/workflows/ci.yml/badge.svg)

Modèle de machine learning qui estime le prix de vente d'un appartement parisien à partir
des **Demandes de Valeurs Foncières (DVF)**, la base publique de toutes les transactions
immobilières en France. Le projet va de la donnée brute jusqu'à une **API d'estimation**
conteneurisée.

- **141 100 ventes** d'appartements à Paris (2021 → 2025) après nettoyage
- Évaluation **temporelle** : entraînement sur 2021-2024, test sur les **27 929 ventes de 2025**
- **Erreur médiane de 11,8 %** sur le prix, contre 13,3 % pour la référence « prix au m² de l'arrondissement »
- API FastAPI + Dockerfile, tests unitaires, CI GitHub Actions

![Tendance du marché](reports/figures/tendance_marche.png)

## Résultats (test sur les ventes 2025)

| Modèle | Erreur médiane (%) | Erreur médiane (€) | Ventes à ±10 % | Ventes à ±20 % | R² (log prix) |
|---|---:|---:|---:|---:|---:|
| Référence : médiane de l'arrondissement (12 derniers mois) | 13,3 % | 51 700 € | 39,0 % | 67,5 % | 0,889 |
| Ridge (régression linéaire) | 13,7 % | 52 500 € | 37,6 % | 67,3 % | 0,887 |
| LightGBM | 11,8 % | 46 200 € | 43,3 % | 72,7 % | 0,906 |
| **LightGBM + prix des ventes voisines** | **11,8 %** | **45 800 €** | **43,6 %** | **73,3 %** | **0,907** |

Ces chiffres sont reproductibles avec `make all` et sont écrits dans
[`reports/metrics.json`](reports/metrics.json).

### Ce qu'il faut en retenir

- **La localisation fait l'essentiel du prix.** Le prix médian des 30 ventes les plus proches
  représente à elle seule plus de la moitié du gain total des arbres (figure plus bas). La référence « arrondissement » est déjà solide,
  ce qui rappelle qu'un modèle doit toujours être comparé à une règle simple.
- **Le gradient boosting apporte un vrai gain** sur la régression linéaire (≈ 2 points
  d'erreur en moins, +6 points de ventes estimées à ±10 %), grâce aux interactions
  localisation × surface × période.
- **Le plafond vient des données, pas du modèle.** DVF ne contient ni l'étage, ni l'état,
  ni l'exposition, ni la présence d'un ascenseur. Deux appartements identiques dans DVF
  peuvent se vendre à 20 % d'écart. Aller plus loin demanderait d'autres sources (DPE de
  l'ADEME, BDNB pour l'année de construction...).
- **La tendance est gérée explicitement** : les prix ont baissé d'environ 10 % entre 2022 et
  2024 (figure ci-dessus). Une validation croisée aléatoire aurait masqué ce problème ; le
  découpage temporel mesure la performance dans les conditions réelles d'utilisation.

| Prédit vs réel | Erreur par arrondissement |
|---|---|
| ![](reports/figures/predit_vs_reel.png) | ![](reports/figures/erreur_par_arrondissement.png) |

![Importance des variables](reports/figures/importance_variables.png)

## Démarche

### 1. Nettoyage ([`clean.py`](src/dvf_paris/clean.py))

Dans DVF, une vente est éclatée en **une ligne par local** (appartement, cave, parking...) et
la `valeur_fonciere` est **répétée** sur chaque ligne. Additionner ou moyenner naïvement
donne des prix faux. Règles appliquées :

| Règle | Raison |
|---|---|
| `nature_mutation == "Vente"` | exclut échanges, adjudications, VEFA (logique de prix différente) |
| exactement 1 appartement, 0 maison, 0 local commercial par vente | sinon le prix ne peut pas être attribué à un bien |
| caves / parkings conservés, comptés dans `nb_dependances` | ils font partie du prix |
| surface 9-250 m², 1-8 pièces, 4 000-30 000 €/m², prix ≥ 50 000 € | retire les erreurs de saisie et les ventes atypiques (≈ 6 % des ventes) |

420 058 lignes brutes → 149 673 ventes d'appartement → **141 100 ventes** retenues.

### 2. Features ([`features.py`](src/dvf_paris/features.py))

- surface, pièces, surface par pièce, nombre de dépendances et de lots ;
- temps continu (`t` en années) et mois, pour la tendance et la saisonnalité ;
- latitude, longitude, arrondissement ;
- **prix au m² médian des 30 ventes voisines** et distance médiane à ces ventes, calculés
  avec un `BallTree` (distance haversine).

Cette dernière feature utilise la cible : elle est donc implémentée comme un transformer
scikit-learn qui, **sur les données d'entraînement, exclut la vente elle-même** de son
voisinage (sinon le modèle « voit » la réponse). Ce comportement est couvert par des tests,
y compris le cas de plusieurs ventes aux mêmes coordonnées (même immeuble).

### 3. Modélisation ([`model.py`](src/dvf_paris/model.py))

La cible est `log(prix au m²)` : l'erreur devient relative (10 % pèse pareil sur un studio et
un 5 pièces) et la variance est stabilisée. Le prix total vaut `exp(prédiction) × surface`.
Tout est encapsulé dans des `Pipeline` scikit-learn pour que le pré-traitement appris sur le
train soit appliqué à l'identique en test et en production.

Les métriques sont exprimées **en euros et en pourcentage**, compréhensibles par un
utilisateur métier, plutôt qu'en RMSE sur le log.

### 4. Mise à disposition ([`api.py`](src/dvf_paris/api.py))

Le modèle final est réentraîné sur toutes les ventes et servi par une API FastAPI avec
validation des entrées (Pydantic : coordonnées dans Paris, surfaces plausibles...).

```bash
curl -X POST localhost:8000/estimation -H "Content-Type: application/json" \
  -d '{"latitude": 48.8566, "longitude": 2.3522, "arrondissement": 4, "surface": 45, "pieces": 2}'
```

```json
{"prix_estime": 516000.0, "prix_m2_estime": 11462.0, "fourchette_basse": 454000.0, "fourchette_haute": 578000.0}
```

La fourchette (±12 %) correspond à l'erreur médiane observée en test : environ une vente
sur deux tombe dedans. Documentation interactive sur `http://localhost:8000/docs`.

## Lancer le projet

```bash
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
make install
make all      # téléchargement (~10 Mo), nettoyage, entraînement (~2 min)
make serve    # API sur http://localhost:8000
make test
```

Sans `make` : `python -m dvf_paris.download`, puis `python -m dvf_paris.clean`, puis
`python -m dvf_paris.train`.

Avec Docker (après `make all`) :

```bash
docker build -t dvf-paris .
docker run -p 8000:8000 dvf-paris
```

## Structure

```
src/dvf_paris/
├── config.py      # chemins, années, seuils de nettoyage
├── download.py    # téléchargement idempotent des fichiers DVF
├── clean.py       # lignes DVF -> une ligne par vente d'appartement
├── features.py    # features + transformer "prix des voisins" sans fuite
├── model.py       # modèles comparés + métriques métier
├── train.py       # split temporel, évaluation, export modèle et rapport
├── report.py      # figures
└── api.py         # API FastAPI
tests/             # nettoyage, absence de fuite, modèle, API
```

## Limites

- Le modèle ne connaît pas l'état, l'étage ni les prestations : c'est une estimation « de
  marché », pas une expertise.
- Les ventes très atypiques (hôtels particuliers, ventes à prix symbolique) sont exclues par
  le filtrage et seront mal estimées.
- Le marché évolue : le modèle doit être réentraîné à chaque publication des DVF (semestrielle).

## Données

[Demandes de valeurs foncières géolocalisées](https://www.data.gouv.fr/fr/datasets/demandes-de-valeurs-foncieres-geolocalisees/),
Etalab / DGFiP, Licence Ouverte 2.0.
