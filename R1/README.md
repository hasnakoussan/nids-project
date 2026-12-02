# R1 — Sélection, exploration et préparation des données

## 1. Présentation de la responsabilité R1

La responsabilité R1 concerne le cycle de préparation des données du projet
NIDS (Network Intrusion Detection System).

Son objectif est de fournir aux composants de machine learning et de détection
d'anomalies des données réseau fiables, documentées et adaptées au traitement
distribué avec Hadoop, HDFS et Apache Spark.

Les missions de R1 sont :

- Étudier et comparer les jeux de données candidats.
- Justifier le choix du dataset utilisé par le projet.
- Télécharger, organiser et vérifier les données originales.
- Comprendre le schéma et la signification des caractéristiques.
- Effectuer des contrôles de qualité et des analyses exploratoires.
- Identifier les valeurs suspectes, redondances et biais potentiels.
- Préparer les données nécessaires aux travaux de R2 et R3.
- Documenter les décisions et garantir la reproductibilité.

## 2. Sélection du jeu de données

### 2.1 Dataset retenu

**NF-UNSW-NB15-v2**

Le dataset NF-UNSW-NB15-v2 est une version basée sur le format NetFlow du
jeu de données UNSW-NB15. Il appartient à la famille des datasets NetFlow
v2 développés par le Cyber Research Centre de l'Université du Queensland.

Il utilise un ensemble standardisé de 43 caractéristiques NetFlow et contient
des flux réseau normaux et malveillants.

Principales caractéristiques :

| Propriété | Valeur |
|---|---|
| Nom | NF-UNSW-NB15-v2 |
| Format | CSV |
| Nombre de flux | 2 390 275 |
| Nombre total de colonnes | 45 |
| Caractéristiques explicatives | 43 |
| Cible binaire | Label |
| Cible multiclasses | Attack |
| Nombre de classes | 10 |
| Trafic normal | Benign |
| Familles d'attaques | 9 |

Les deux colonnes de sortie sont :

- `Label` : classification binaire (0 = Benign, 1 = Attack).
- `Attack` : catégorie du trafic (Benign ou famille d'attaque).

### 2.2 Pourquoi ce dataset ?

Le choix de NF-UNSW-NB15-v2 repose sur plusieurs critères liés aux objectifs
techniques du projet.

**1. Compatibilité avec une architecture NIDS basée sur NetFlow**

Le projet vise à analyser des flux réseau et non à effectuer uniquement
une inspection des charges utiles des paquets.

Le format NetFlow fournit des caractéristiques synthétiques décrivant les
communications : adresses, ports, protocole, volumes de données, paquets,
durées et indicateurs TCP.

Cela correspond directement à l'objectif d'une détection d'intrusions
à partir des caractéristiques des flux.

**2. Ensemble de caractéristiques standardisé**

Les 43 caractéristiques NetFlow v2 permettent de travailler sur un schéma
structuré et commun.

Cette standardisation facilite :

- L'exploration et la préparation des données.
- La définition d'un schéma partagé entre les membres.
- Le traitement avec Pandas puis Spark.
- La comparaison des approches supervisées et non supervisées.
- Une éventuelle extension vers d'autres datasets NetFlow v2.

**3. Volume adapté au projet Big Data**

Avec environ 2,39 millions de flux, le dataset est suffisamment volumineux
pour étudier le traitement distribué sans commencer par un volume excessif
pour les ressources disponibles.

Il permet notamment de préparer des expériences avec :

- Hadoop HDFS pour le stockage distribué.
- Spark pour le traitement des données.
- Des modèles de classification supervisée.
- Des méthodes de détection d'anomalies.

**4. Diversité des attaques**

Le dataset contient neuf familles d'attaques en plus du trafic normal.

Cette diversité permet d'étudier à la fois :

- La distinction entre trafic normal et trafic malveillant.
- La classification multiclasses des familles d'attaques.
- La capacité d'un modèle à détecter différentes formes de comportements
  malveillants.

**5. Adaptation aux deux approches de détection**

Le dataset offre une cible binaire et une cible multiclasses, ce qui est
utile pour les expérimentations supervisées de R2.

Il contient également une importante quantité de trafic Benign, qui peut
servir de base à la préparation des données normales pour l'approche
d'apprentissage de R3.

Cette utilisation nécessitera toutefois une sélection et une validation
spécifiques des données.

### 2.3 Comparaison des datasets étudiés

Les trois candidats considérés sont CIC-IDS2017, NF-UNSW-NB15-v2 et
NF-UQ-NIDS-v2.

| Critère | CIC-IDS2017 | NF-UNSW-NB15-v2 | NF-UQ-NIDS-v2 |
|---|---|---|---|
| Format principal | CICFlowMeter / PCAP | NetFlow v2 | NetFlow v2 |
| Caractéristiques | Plus de 80 selon la version | 43 | 43 |
| Origine | Environnement CIC | UNSW-NB15 | Plusieurs datasets |
| Nature | Trafic normal et attaques | Trafic normal et attaques | Multi-source |
| Intérêt principal | Analyse détaillée du trafic | Étude des flux et classification | Diversité des environnements |
| Complexité initiale | Gestion des PCAP et des features CIC | Schéma NetFlow structuré | Harmonisation multi-source |

**CIC-IDS2017**

CIC-IDS2017 propose du trafic normal et plusieurs scénarios d'attaque
capturés sur cinq jours. Il fournit des fichiers PCAP ainsi que des
caractéristiques extraites avec CICFlowMeter.

Il est intéressant pour les analyses approfondies à partir des captures
réseau et pour les expériences utilisant ses caractéristiques spécifiques.

Cependant, son schéma CICFlowMeter diffère du schéma NetFlow v2 utilisé
dans notre approche. Son adoption aurait donc nécessité un travail
supplémentaire d'adaptation des caractéristiques.

**NF-UNSW-NB15-v2**

Ce dataset fournit directement un schéma NetFlow v2 de 43 caractéristiques.
Il possède un volume de 2,39 millions de flux et neuf familles d'attaques.

Il représente un compromis pertinent entre volume, diversité des classes,
structure des données et compatibilité avec le traitement distribué envisagé.

**NF-UQ-NIDS-v2**

NF-UQ-NIDS-v2 est un dataset composite qui regroupe plusieurs sources
de trafic et différents environnements.

Cette diversité est intéressante pour les études de généralisation et
les comparaisons entre environnements.

Cependant, pour la première version du projet, commencer avec un dataset
source unique facilite la compréhension des données, l'analyse des labels
et la reproductibilité des expérimentations.

**Décision**

NF-UNSW-NB15-v2 a été retenu comme dataset principal de la première version
du projet.

Ce choix ne signifie pas que les autres datasets sont moins pertinents :
ils constituent des possibilités d'extension et de comparaison ultérieures.

## 3. Structure et distribution des données

### 3.1 Distribution des classes

Le dataset contient 2 390 275 flux répartis comme suit :

| Classe | Nombre de flux |
|---|---:|
| Benign | 2 295 222 |
| Exploits | 31 551 |
| Fuzzers | 22 310 |
| Generic | 16 560 |
| Reconnaissance | 12 779 |
| DoS | 5 794 |
| Analysis | 2 299 |
| Backdoor | 2 169 |
| Shellcode | 1 427 |
| Worms | 164 |
| **Total** | **2 390 275** |

La distribution binaire est :

| Type | Nombre | Pourcentage |
|---|---:|---:|
| Benign | 2 295 222 | 96,02 % |
| Attack | 95 053 | 3,98 % |

### 3.2 Déséquilibre des classes

Le dataset présente un déséquilibre important entre le trafic normal
et le trafic malveillant.

La classe Benign représente environ 96,02 % des données, contre 3,98 %
pour l'ensemble des attaques.

Ce déséquilibre doit être pris en compte lors de l'entraînement et de
l'évaluation des modèles.

L'accuracy seule ne sera pas suffisante pour juger les performances.
Il faudra notamment examiner la précision, le rappel, le F1-score,
la matrice de confusion et les résultats par classe.

Pour l'approche multiclasses, les catégories rares, notamment Worms,
nécessiteront une attention particulière.

### 3.3 Caractéristiques NetFlow

Les 43 caractéristiques décrivent différents aspects des communications :

- Adresses IPv4 source et destination.
- Ports source et destination.
- Protocoles réseau et applicatifs.
- Volumes de données entrants et sortants.
- Nombre de paquets.
- Durées et intervalles des flux.
- Tailles des paquets.
- Flags TCP.
- Informations TTL.
- Compteurs de retransmission.
- Informations ICMP.

La description détaillée des caractéristiques est fournie dans le fichier
`NetFlow_v2_Features.csv` livré avec le dataset.

## 4. Organisation et intégrité des données

### 4.1 Organisation locale

Le dataset original est conservé en dehors de Git.

Organisation utilisée pendant l'exploration :

```text
datasets/
└── NF-UNSW-NB15-v2/
    ├── raw/
    │   ├── NF-UNSW-NB15-v2.zip
    │   └── extracted/
    │       └── .../
    │           └── data/
    │               ├── NF-UNSW-NB15-v2.csv
    │               └── NetFlow_v2_Features.csv
    └── processed/
```

Les fichiers originaux ne sont pas versionnés afin d'éviter de publier
des fichiers volumineux dans le dépôt Git.

### 4.2 Vérification de l'intégrité

L'archive téléchargée a été extraite et contrôlée à l'aide du manifeste
SHA-1 fourni avec les fichiers.

Les fichiers extraits ont été vérifiés par rapport aux sommes de contrôle
du manifeste.

Cette étape permet de vérifier que les fichiers extraits correspondent
aux fichiers attendus dans l'archive.

## 5. Audit de qualité des données

Les contrôles suivants ont été effectués sur le fichier CSV original.

| Contrôle | Résultat |
|---|---|
| Nombre de lignes | 2 390 275 |
| Nombre de colonnes | 45 |
| Valeurs manquantes | Aucune détectée |
| Valeurs numériques négatives | Aucune détectée |
| Valeurs infinies | Aucune détectée |
| Lignes entièrement dupliquées sur 45 colonnes | Aucune détectée |

L'absence de valeurs manquantes ou de lignes entièrement dupliquées
ne signifie pas que toutes les caractéristiques sont directement prêtes
pour l'apprentissage.

Des analyses complémentaires sont nécessaires pour comprendre les
relations entre les variables, les valeurs atypiques et les éventuels
biais liés aux caractéristiques.

## 6. Analyse des doublons de caractéristiques

Une analyse spécifique a été réalisée en utilisant uniquement les
43 caractéristiques explicatives, sans les colonnes `Label` et `Attack`.

Résultats :

- 2 450 groupes de vecteurs de caractéristiques répétés.
- Aucun conflit de label binaire dans ces groupes.
- 2 450 groupes présentent des catégories d'attaque différentes.
- Aucun groupe ne mélange les labels Benign et Attack.
- 14 488 lignes appartiennent à ces groupes répétés.

**Interprétation**

Deux flux peuvent avoir exactement les mêmes valeurs sur les 43
caractéristiques tout en appartenant à des catégories d'attaque différentes.

Cela peut être problématique pour une classification multiclasses.

Il ne faut donc pas supprimer automatiquement ces observations.

Une stratégie de séparation et d'évaluation devra tenir compte de ces
répétitions pour éviter qu'un même vecteur de caractéristiques soit
présent à la fois dans l'entraînement et le test avec des catégories
différentes.

## 7. Analyse des caractéristiques et anomalies détectées

### 7.1 Adresses IP et ports

Les colonnes `IPV4_SRC_ADDR` et `IPV4_DST_ADDR` présentent chacune
40 valeurs uniques dans le dataset analysé.

Les ports source et destination présentent une cardinalité élevée :

- `L4_SRC_PORT` : 64 601 valeurs uniques.
- `L4_DST_PORT` : 64 625 valeurs uniques.

Ces caractéristiques peuvent être fortement associées à certaines
classes de trafic.

Elles peuvent donc permettre à un modèle d'apprendre des raccourcis
liés à l'environnement de capture plutôt que des comportements
généralisables.

Aucune conclusion définitive de fuite de données n'est établie à ce stade.
Une analyse complémentaire et des tests d'ablation seront nécessaires.

### 7.2 Protocoles

`PROTOCOL` possède 255 valeurs distinctes.

`L7_PROTO` possède 86 valeurs distinctes. La valeur 0 apparaît
dans environ 1 519 309 lignes, soit environ 63,6 % du dataset.

Une investigation a également identifié 588 valeurs non entières dans
`L7_PROTO` :

- 561 associées à des flux Attack.
- 27 associées à des flux Benign.

Ces observations nécessitent une validation de la signification des
valeurs avant toute conversion ou suppression.

La colonne est conservée pour les analyses futures.

### 7.3 Durées

`FLOW_DURATION_MILLISECONDS` présente une distribution fortement
concentrée sur zéro :

- 2 246 071 valeurs égales à zéro, soit environ 93,97 %.
- 144 204 valeurs positives, soit environ 6,03 %.
- Maximum observé : 4 294 965.

Plusieurs quantiles sont égaux à zéro et de nombreuses valeurs positives
sont proches de 4 294 952.

Cette distribution atypique doit être étudiée avant toute normalisation
ou transformation.

Les colonnes `DURATION_IN` et `DURATION_OUT` présentent également
une forte concentration de zéros.

### 7.4 Relations entre caractéristiques

Les relations suivantes ont été vérifiées sur l'ensemble du dataset :

| Variables | Résultat | Décision actuelle |
|---|---|---|
| LONGEST_FLOW_PKT / MAX_IP_PKT_LEN | Corrélation 1,0 et égalité exacte | Redondance confirmée |
| ICMP_TYPE / ICMP_IPV4_TYPE | Corrélation 1,0, mais égalité seulement sur 29,15 % des lignes | Conserver |
| OUT_BYTES / RETRANSMITTED_OUT_BYTES | Corrélation 0,999980, valeurs non identiques | Conserver |
| MIN_TTL / MAX_TTL | Corrélation 0,999950, valeurs non identiques | Conserver |
| IN_BYTES / RETRANSMITTED_IN_BYTES | Corrélation 0,999248, valeurs non identiques | Conserver |
| TCP_FLAGS / CLIENT_TCP_FLAGS | Corrélation 0,990971 | À évaluer |
| TCP_FLAGS / SERVER_TCP_FLAGS | Corrélation 0,986979 | À évaluer |
| CLIENT_TCP_FLAGS / SERVER_TCP_FLAGS | Forte corrélation | À évaluer |

La paire `LONGEST_FLOW_PKT` et `MAX_IP_PKT_LEN` est exactement identique
sur toutes les lignes analysées. Elle constitue une redondance confirmée.

Les autres corrélations élevées ne suffisent pas à démontrer que deux
caractéristiques sont interchangeables.

Aucune suppression définitive de caractéristiques n'a été effectuée.

### 7.5 Absence de timestamp

Aucune colonne de date ou d'horodatage n'a été identifiée dans le CSV
ni dans la documentation des caractéristiques.

Les colonnes de durée représentent des durées de flux et non des dates.

Un découpage chronologique train/test ne peut donc pas être réalisé
à partir des informations actuellement disponibles.

## 8. Scripts d'exploration

Les scripts sont organisés dans `R1/scripts/`.

| Script | Responsabilité |
|---|---|
| `audit_correlations.py` | Analyse exploratoire des corrélations sur un échantillon |
| `check_correlations.py` | Vérification de relations sélectionnées sur le dataset complet |
| `check_rates.py` | Investigation des valeurs non entières de L7_PROTO |
| `create_sample.py` | Création d'un échantillon représentatif équilibré |
| `investigate_flags.py` | Analyse des caractéristiques TCP_FLAGS |
| `investigate_pairs.py` | Investigation de relations entre plusieurs paires de caractéristiques |

### Échantillon représentatif

Le script `create_sample.py` génère un échantillon de 100 lignes :

- 10 lignes par classe.
- 10 classes.
- Échantillonnage reproductible avec `random_state=42`.

Cet échantillon est destiné aux tests rapides de schéma et de compatibilité.

Il ne doit pas être utilisé pour mesurer les performances des modèles,
car sa distribution artificiellement équilibrée ne représente pas
la distribution originale.

## 9. Installation et exécution

### 9.1 Dépendances

Les dépendances spécifiques à R1 sont isolées dans :

```text
R1/requirements.txt
```

Installation depuis la racine du dépôt :

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r R1/requirements.txt
```

### 9.2 Emplacement attendu du dataset

Les scripts utilisent actuellement des chemins relatifs à la racine
du dépôt.

Le fichier CSV doit être accessible à l'emplacement suivant :

```text
datasets/NF-UNSW-NB15-v2/raw/extracted/
fe6cb615d161452c_MOHANAD_A4706/data/NF-UNSW-NB15-v2.csv
```

Les scripts doivent être lancés depuis la racine du dépôt :

```bash
python3 R1/scripts/audit_correlations.py
python3 R1/scripts/check_correlations.py
python3 R1/scripts/check_rates.py
python3 R1/scripts/create_sample.py
python3 R1/scripts/investigate_flags.py
python3 R1/scripts/investigate_pairs.py
```

Les scripts qui lisent le dataset complet peuvent nécessiter plusieurs
minutes et une quantité de mémoire importante.

## 10. Préparation pour R2 et R3

### R2 — Apprentissage supervisé

Les résultats de R1 doivent permettre à R2 de définir :

- Les caractéristiques d'entrée.
- La cible binaire ou multiclasses.
- Le traitement des variables catégorielles.
- Les stratégies de séparation des données.
- Les métriques adaptées au déséquilibre des classes.
- Les tests d'ablation des caractéristiques suspectes.

Les doublons de vecteurs de caractéristiques et les associations entre
certaines variables et les labels devront être pris en compte.

### R3 — Détection d'anomalies

Pour l'approche basée sur un autoencodeur, le trafic Benign peut constituer
la base d'apprentissage du comportement normal.

Une préparation spécifique devra définir :

- La sélection des flux Benign.
- Le nettoyage et l'encodage des caractéristiques.
- La normalisation adaptée aux distributions observées.
- La séparation entraînement, validation et test.
- La stratégie de conservation des données d'attaque pour l'évaluation.

La taille finale de l'échantillon Benign devra être définie avec R3
en fonction des ressources disponibles et du protocole expérimental.

## 11. État d'avancement

### Travaux réalisés

- [x] Comparaison des datasets candidats.
- [x] Sélection de NF-UNSW-NB15-v2.
- [x] Téléchargement et extraction.
- [x] Vérification du manifeste SHA-1.
- [x] Inspection du schéma et de la documentation.
- [x] Analyse de la distribution des classes.
- [x] Contrôle des valeurs manquantes et invalides.
- [x] Audit des doublons.
- [x] Analyse des caractéristiques et corrélations.
- [x] Étude des valeurs atypiques de L7_PROTO et des durées.
- [x] Création des scripts d'exploration.

### Travaux restant à réaliser

- [ ] Finaliser l'analyse des valeurs atypiques.
- [ ] Étudier les stratégies de traitement des IP et des ports.
- [ ] Évaluer les caractéristiques redondantes par ablation.
- [ ] Définir le schéma de données commun avec R2 et R3.
- [ ] Construire un pipeline de prétraitement reproductible.
- [ ] Préparer les données finales destinées à R2.
- [ ] Préparer le sous-ensemble Benign destiné à R3.
- [ ] Valider les formats CSV/Parquet et l'intégration Spark/HDFS.

## 12. Limites et précautions

- Les analyses réalisées ne constituent pas encore un pipeline final
  de prétraitement.
- Aucune normalisation définitive n'a été appliquée.
- Aucune stratégie finale de rééquilibrage n'a été adoptée.
- Aucune sélection définitive de caractéristiques n'a été effectuée.
- Aucun découpage final train/validation/test n'a été réalisé.
- L'absence de timestamp empêche actuellement une séparation temporelle.
- Les résultats obtenus sur ce dataset ne garantissent pas une
  généralisation à tous les environnements réseau.

## 13. Sources et références

1. University of Queensland — Machine Learning-Based NIDS Datasets:
   https://www.cyber.uq.edu.au/project/machine-learning-based-nids-datasets

2. Sarhan, Layeghy et Portmann — Towards a Standard Feature Set for
   Network Intrusion Detection System Datasets, 2022:
   https://doi.org/10.1007/s11036-021-01843-0

3. University of New Brunswick — CIC-IDS2017:
   https://www.unb.ca/cic/datasets/ids-2017.html

4. UQ Research Data Manager — NF-UNSW-NB15-v2:
   https://rdm.uq.edu.au/

**Note sur la licence :** les conditions de réutilisation du dataset doivent
être respectées. La fiche UQ indique une restriction concernant l'utilisation
commerciale. Pour une utilisation académique, citer les travaux scientifiques
associés au dataset.

---

**Responsabilité : R1 — Données**
