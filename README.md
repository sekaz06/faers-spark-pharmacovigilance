# Pharmacovigilance à grande échelle avec Apache Spark

Détection de signaux et prédiction de la gravité sur **FAERS**, la base des déclarations d'effets indésirables médicamenteux de la FDA (année 2024).

![Couverture du projet](figures/couverture.png)

**Stack :** PySpark 3.5 · Spark SQL · Spark MLlib · MLflow · RAPIDS Accelerator (GPU, Colab)
**Contexte :** projet individuel, Télécom SudParis, décembre 2026

---

## Objectifs

1. **Détecter des signaux médicament → effet indésirable** grâce aux mesures de disproportionnalité classiques en pharmacovigilance (PRR, ROR, IC bayésien).
2. **Prédire la gravité d'une déclaration** (hospitalisation ou décès) pour aider à prioriser la relecture des dossiers.
3. **Faire le bilan de Spark** : ce qu'il apporte et ses limites à ce volume, mesures à l'appui.

## Données

- **Source :** [FAERS Quarterly Data Extract Files](https://fis.fda.gov/extensions/FPD-QDE-FAERS/FPD-QDE-FAERS.html), du 1er au 4e trimestre 2024
- **7 tables** reliées par `primaryid` : DEMO, DRUG, REAC, OUTC, INDI, THER, RPSR
- **23,4 millions de lignes**, 1,6 Go de texte brut

Les données ne sont pas versionnées dans ce dépôt. Le notebook les télécharge directement depuis le site de la FDA (cellule 2).

## Chaîne de traitement

```
FAERS (ASCII) → Parquet → nettoyage par table → table `reports` (1 ligne = 1 déclaration)
             → signaux PRR / ROR / IC  → FPGrowth  → classifieur de gravité → MLflow
```

![Entonnoir du nettoyage](figures/entonnoir_nettoyage.png)

**Nettoyage et intégration (Spark SQL)**
- Conversion en Parquet : la place sur le disque est divisée par 5,3
- Dédoublonnage : dernière version de chaque dossier (`Window` + `row_number`), puis retrait des dossiers supprimés (`left_anti`). On passe de 1 619 665 à **1 480 549 déclarations**
- Normalisation des noms de médicaments (sels, hydrates, suffixes des biosimilaires, associations) : 50 592 → 48 634 noms
- Détection d'anomalies, par exemple des nourrissons de plus de 100 kg (le poids de la mère saisi à la place) et des « méga-déclarations » (0,11 % des dossiers produisent 31 % des couples médicament-effet)
- Agrégations avec `pivot`, `explode`, `collect_set` et les fonctions sur tableaux, sans UDF ; broadcast joins et `cache`

## Résultats

### 1. Signaux de pharmacovigilance

- 346 825 couples médicament-effet évalués en environ 9 secondes
- **8 effets connus sur 8 retrouvés** (contrôle de cohérence)
- Le filtre des méga-déclarations fait passer de 298 991 à **195 667 signaux**, sans perdre les contrôles positifs

![Signaux les plus forts](figures/top_signaux.png)

> Un signal est une **association statistique, pas une preuve de causalité** : c'est une hypothèse à faire examiner par des experts.

### 2. Associations de médicaments (FPGrowth)

- Retrouve les protocoles connus (R-CHOP, traitements anti-rejet de greffe)
- 4 070 règles en se limitant aux polythérapies, calculées en 49 s au lieu de 175 s

### 3. Classifieur de gravité (MLlib)

`Pipeline` : `StringIndexer` → `OneHotEncoder` → `Imputer` → `CountVectorizer` (médicaments, indications) → `VectorAssembler` → `StandardScaler`, puis régression logistique, forêt aléatoire et gradient boosting, avec `CrossValidator`. Les variables qui révèlent directement la réponse (les effets déclarés, le type de déclaration) ont été exclues.

| Modèle (toutes déclarations) | AUC-PR |
|---|---|
| Régression logistique | 0,572 |
| Forêt aléatoire | 0,559 |
| Gradient boosting | 0,592 |

![Courbes précision-rappel](figures/courbes_precision_rappel.png)

**Un artefact détecté :** le pays d'origine est la variable la plus importante. La règle de transmission à la FDA fait que les déclarations étrangères sont surtout des cas graves.

![Importance des variables](figures/importance_variables.png)
![Gravité selon le déclarant et l'origine](figures/gravite_origine.png)

**Modèle final** (régression logistique, déclarations américaines) : **AUC-ROC de 0,815**. En relisant 25 % des déclarations, on repère 63 % des cas graves.

### 4. Accélération GPU (RAPIDS, Google Colab)

- La requête de détection de signaux s'exécute entièrement sur le GPU, de la lecture du Parquet au filtre final
- Accélération de **×1,8 à ×5,4** sans modifier le code

## Bilan de Spark

| ✅ Points forts | ⚠️ Limites mesurées |
|---|---|
| Une seule API, de l'ingestion au modèle | Pas plus rapide que pandas sur une seule machine à ce volume (5,2 s contre 4,8 s) |
| Parquet et lecture des seules colonnes utiles | Débordement sur disque avec 8 Go de RAM pour les arbres (boosting : 495 s contre 4 s pour la régression logistique) |
| `cache` : entraînement réduit de 30 s à 4 s | Une jointure interne par défaut a supprimé 442 461 lignes sans aucune erreur |
| Accélération GPU sans réécriture | Le GPU n'accélère pas MLlib |

**Conclusion :** à ce volume, Spark se justifie par le passage à l'échelle et son écosystème, pas par la vitesse.

## Reproduire le projet

```bash
conda create -n faers python=3.11 openjdk=17 -c conda-forge
conda activate faers
pip install -r requirements.txt
jupyter lab FAERS.ipynb
```

La première cellule détecte si le notebook tourne en local ou sur Colab et crée les dossiers `raw/` et `parquet/`. Prévoir environ 3 Go d'espace disque.

Interface MLflow :

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Limites et perspectives

- Biais de déclaration (notoriété des effets, procès, déclarations stimulées) et doublons résiduels
- Validation des signaux avec un référentiel externe (SIDER)
- Ajout d'années supplémentaires et d'un critère dédié aux interactions médicamenteuses

---

*Données publiques de la FDA. Ce projet est un exercice académique et ne constitue pas une évaluation de la sécurité des médicaments.*
