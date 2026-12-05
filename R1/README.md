# R1 — Sélection, exploration, audit et préparation des données

## 1. Présentation de la responsabilité R1

La responsabilité R1 couvre le cycle de gestion, d'exploration, d'audit et de préparation des données du projet **NIDS (Network Intrusion Detection System)**.

Son objectif est de fournir aux composants de détection supervisée et non supervisée des données réseau fiables, documentées, reproductibles et adaptées aux traitements distribués avec Hadoop, HDFS et Apache Spark.

Les principales responsabilités de R1 sont les suivantes :

- Étudier et comparer les jeux de données candidats.
- Justifier le choix du dataset principal.
- Télécharger, organiser et vérifier l'intégrité des données originales.
- Étudier le schéma et la signification des caractéristiques.
- Réaliser des contrôles de qualité et des analyses exploratoires.
- Identifier les valeurs atypiques, les redondances et les biais potentiels.
- Définir une configuration commune de caractéristiques candidates.
- Préparer les données et les informations nécessaires aux travaux de R2 et R3.
- Documenter les résultats, les limites et les décisions techniques.
- Garantir la traçabilité et la reproductibilité des traitements.

R1 intervient en amont des expérimentations de modélisation. Les transformations définitives doivent être coordonnées avec R2 et R3 afin de préserver la cohérence du protocole expérimental.

---

## 2. Sélection du jeu de données

### 2.1 Dataset retenu

**NF-UNSW-NB15-v2**

NF-UNSW-NB15-v2 est un dataset de détection d'intrusions réseau fondé sur un schéma de caractéristiques NetFlow v2. Il contient des flux normaux et malveillants décrits par 43 caractéristiques explicatives originales.

| Propriété | Valeur |
|---|---|
| Nom | NF-UNSW-NB15-v2 |
| Format | CSV |
| Nombre de flux | 2 390 275 |
| Nombre total de colonnes | 45 |
| Caractéristiques explicatives originales | 43 |
| Cible binaire | `Label` |
| Cible multiclasses | `Attack` |
| Nombre de catégories | 10 |
| Trafic normal | Benign |
| Familles d'attaques | 9 |

Les deux colonnes cibles sont :

- `Label` : classification binaire, avec `0` pour Benign et `1` pour Attack.
- `Attack` : catégorie du trafic, avec Benign ou l'une des neuf familles d'attaques.

### 2.2 Justification du choix

Le choix de ce dataset repose sur plusieurs critères.

**Compatibilité avec une architecture NIDS basée sur les flux**

Le projet vise à détecter les comportements réseau à partir de caractéristiques de flux. Le format NetFlow fournit notamment des informations sur les protocoles, les volumes de données, les nombres de paquets, les durées et les indicateurs TCP.

**Schéma structuré**

Les 43 caractéristiques NetFlow v2 facilitent la définition d'un schéma commun, l'exploration avec Pandas et les traitements ultérieurs avec Spark.

**Volume adapté au projet**

Les 2,39 millions de flux constituent un volume pertinent pour expérimenter les traitements de données et l'architecture distribuée envisagée.

**Diversité des catégories**

Le dataset permet d'étudier la détection binaire ainsi que la classification multiclasses de neuf familles d'attaques.

**Compatibilité avec les approches supervisées et non supervisées**

Les labels permettent les expérimentations supervisées de R2. La quantité de trafic Benign fournit également une base pour préparer les données normales utilisées dans l'approche de détection d'anomalies de R3.

### 2.3 Comparaison des datasets candidats

Trois datasets ont été considérés lors de la sélection :

| Critère | CIC-IDS2017 | NF-UNSW-NB15-v2 | NF-UQ-NIDS-v2 |
|---|---|---|---|
| Format | CICFlowMeter / PCAP | NetFlow v2 | NetFlow v2 |
| Caractéristiques | Plus de 80 selon la version | 43 | 43 |
| Origine | Environnement CIC | UNSW-NB15 | Plusieurs sources |
| Nature | Trafic normal et attaques | Trafic normal et attaques | Multi-source |
| Intérêt principal | Analyse détaillée des scénarios | Étude des flux et classification | Diversité des environnements |

**CIC-IDS2017**

Ce dataset fournit des captures réseau et des caractéristiques extraites avec CICFlowMeter. Son schéma diffère de NetFlow v2 et aurait nécessité une adaptation supplémentaire.

**NF-UNSW-NB15-v2**

Il fournit directement un schéma NetFlow v2 structuré, avec un volume et une diversité de classes adaptés à la première version du projet.

**NF-UQ-NIDS-v2**

Son caractère multi-source est intéressant pour les études de généralisation. Toutefois, commencer avec un dataset unique facilite l'analyse des labels, la compréhension des caractéristiques et la reproductibilité.

**Décision :** NF-UNSW-NB15-v2 est retenu comme dataset principal de la première version du projet. Les autres datasets restent des possibilités d'extension.

---

## 3. Structure et distribution des données

### 3.1 Distribution des catégories

Le dataset contient 2 390 275 flux répartis entre le trafic normal et neuf familles d'attaques.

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

La distribution binaire est la suivante :

| Type | Nombre | Pourcentage |
|---|---:|---:|
| Benign | 2 295 222 | 96,02 % |
| Attack | 95 053 | 3,98 % |
| **Total** | **2 390 275** | **100 %** |

### 3.2 Déséquilibre des classes

Le dataset présente un déséquilibre important : le trafic normal représente environ 96,02 % des observations.

L'accuracy seule ne permet donc pas d'évaluer correctement les performances des modèles. Une prédiction majoritairement orientée vers la classe Benign pourrait obtenir une accuracy élevée tout en détectant mal les attaques.

Les métriques à considérer comprennent notamment :

- Precision.
- Recall.
- F1-score.
- Matrice de confusion.
- Résultats par classe.
- Macro-F1 et métriques adaptées aux classes minoritaires.

La classe Worms, avec seulement 164 observations, nécessite une attention particulière lors de la séparation des données et de l'évaluation.

### 3.3 Nature des caractéristiques

Les 43 caractéristiques originales décrivent notamment :

- Les adresses IPv4 source et destination.
- Les ports source et destination.
- Les protocoles réseau et applicatifs.
- Les volumes de données entrants et sortants.
- Les nombres de paquets.
- Les durées de flux.
- Les tailles des paquets.
- Les flags TCP.
- Les informations TTL.
- Les compteurs de retransmission.
- Les informations ICMP et DNS.

La documentation fonctionnelle d'origine est fournie dans le fichier `NetFlow_v2_Features.csv` du dataset.

### 3.4 Schéma détaillé du dataset

Le schéma des 45 colonnes est documenté dans :

`R1/schema/dataset_schema.csv`

Ce fichier décrit, pour chaque colonne :

- Son nom.
- Son type Pandas détecté.
- Son type sémantique (`integer`, `float` ou `string`).
- Son rôle dans le dataset.
- Une description fonctionnelle.

La détection des types a été réalisée sur un échantillon de 10 000 lignes.

| Type Pandas détecté | Nombre de colonnes |
|---|---:|
| `int64` | 38 |
| `float64` | 4 |
| `str` | 3 |
| **Total** | **45** |

Répartition des rôles :

| Rôle | Nombre de colonnes |
|---|---:|
| `network_feature` | 41 |
| `network_identifier` | 2 |
| `target` | 2 |
| **Total** | **45** |

**Précaution :** les types Pandas indiqués correspondent à la détection effectuée sur les 10 000 premières lignes. Ils ne constituent pas encore un schéma de typage définitif validé sur l'intégralité du dataset. Une vérification globale reste nécessaire avant de figer le schéma du pipeline.

Le script de génération est disponible dans `R1/scripts/generate_dataset_schema.py`.

---

## 4. Organisation et intégrité des données

### 4.1 Organisation locale

Le dataset original est conservé en dehors du dépôt Git.

Structure utilisée pendant l'exploration :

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

Les fichiers originaux ne sont pas versionnés dans Git en raison de leur taille. Les scripts, configurations et rapports utiles à la reproductibilité sont conservés dans le dépôt.

### 4.2 Vérification d'intégrité

L'archive téléchargée a été extraite et contrôlée à l'aide du manifeste SHA-1 fourni avec les fichiers.

Les sommes de contrôle ont été vérifiées afin de s'assurer que les fichiers extraits correspondent aux fichiers attendus.

Cette vérification concerne l'intégrité des fichiers téléchargés et extraits. Elle ne constitue pas une validation de la qualité sémantique des valeurs contenues dans le dataset.

---

## 5. Audit général de qualité

Les contrôles initiaux ont été réalisés sur le CSV original.

| Contrôle | Résultat |
|---|---|
| Nombre de lignes | 2 390 275 |
| Nombre de colonnes | 45 |
| Valeurs manquantes | Aucune détectée |
| Valeurs numériques négatives | Aucune détectée |
| Valeurs infinies | Aucune détectée |
| Lignes entièrement identiques sur les 45 colonnes | Aucune détectée |

L'absence de valeurs manquantes ou de doublons complets ne signifie pas que les caractéristiques sont directement prêtes pour l'apprentissage.

Des analyses complémentaires ont donc porté sur les répétitions de vecteurs, les corrélations, les valeurs atypiques et les anomalies numériques.

---

## 6. Analyse des répétitions de vecteurs et prévention des fuites de données

### 6.1 Objectif de l'analyse

L'absence de lignes entièrement identiques sur les 45 colonnes n'exclut pas l'existence de flux présentant exactement les mêmes caractéristiques explicatives.

Une analyse complémentaire a donc été réalisée en regroupant les observations selon l'égalité de leurs vecteurs de caractéristiques, sans utiliser les colonnes cibles `Label` et `Attack`.

Cette analyse permet notamment d'identifier les observations qui pourraient être réparties entre plusieurs ensembles lors d'une séparation aléatoire classique.

### 6.2 Résultats sur les 35 caractéristiques candidates

L'analyse réalisée sur la configuration `features` (35 caractéristiques) donne les résultats suivants :

| Indicateur | Résultat |
|---|---:|
| Vecteurs uniques | 1 978 971 |
| Groupes de vecteurs répétés | 213 232 |
| Lignes appartenant à des groupes répétés | 624 536 |
| Lignes supplémentaires dues aux répétitions | 411 304 |
| Groupes mélangeant les deux labels binaires | 73 |

Les 73 groupes mixtes représentent 673 observations :

| Label | Nombre de lignes |
|---|---:|
| Benign | 123 |
| Attack | 550 |
| **Total** | **673** |

Cela signifie que 550 observations Attack possèdent exactement le même vecteur de 35 caractéristiques qu'au moins une observation Benign.

Ces cas constituent une ambiguïté pour un modèle qui ne dispose que de ces 35 variables : les caractéristiques retenues ne suffisent pas à distinguer les observations appartenant aux deux labels dans ces groupes.

### 6.3 Résultats sur la configuration `split_hash`

Une seconde analyse a été réalisée sur les 32 caractéristiques définies dans `split_hash`.

| Indicateur | Résultat |
|---|---:|
| Vecteurs uniques | 103 227 |
| Groupes de vecteurs répétés | 21 926 |
| Lignes appartenant à des groupes répétés | 2 308 974 |
| Lignes supplémentaires dues aux répétitions | 2 287 048 |
| Groupes mélangeant les deux labels binaires | 8 |

Les huit groupes mixtes représentent 1 285 observations.

Le plus grand groupe contient 1 191 lignes :

- Benign : 256.
- Attack : 935.

Répartition des 935 observations Attack par famille :

| Famille | Nombre |
|---|---:|
| Fuzzers | 155 |
| Reconnaissance | 155 |
| DoS | 155 |
| Generic | 155 |
| Backdoor | 126 |
| Exploits | 126 |
| Analysis | 63 |
| **Total** | **935** |

Les groupes mixtes ont fait l'objet de vérifications complémentaires afin de confirmer l'égalité exacte des vecteurs concernés et d'écarter une simple collision de hachage.

### 6.4 Interprétation et implications

Les répétitions ne constituent pas automatiquement des erreurs de données. Plusieurs flux peuvent présenter des caractéristiques identiques tout en appartenant à des familles d'attaques différentes.

Il ne faut donc pas supprimer automatiquement ces observations.

En revanche, répartir des vecteurs identiques entre les ensembles d'entraînement, de validation et de test peut entraîner une fuite de données et conduire à une estimation trop optimiste des performances.

La configuration `split_hash` a été définie pour aider R2 à conserver les groupes concernés dans une même partition.

**Point méthodologique important :** les adresses IP ne font pas partie des configurations `features` (35) et `split_hash` (32). Les résultats de ces deux analyses ne permettent donc pas, à eux seuls, de conclure que les adresses IP expliquent les différences observées entre les groupes. Les trois caractéristiques présentes dans `features` mais absentes de `split_hash` sont :

- `L4_SRC_PORT`
- `L4_DST_PORT`
- `ICMP_IPV4_TYPE`

La stratégie de séparation définitive reste sous la responsabilité de R2. Elle doit conserver une correspondance stable avec `row_id` et éviter qu'un même groupe soit réparti entre plusieurs partitions.

---

## 7. Analyse approfondie des caractéristiques

### 7.1 Adresses IP et ports

Les colonnes d'adresses IP présentent chacune 40 valeurs uniques dans l'analyse initiale documentée.

Les ports présentent une cardinalité élevée :

- `L4_SRC_PORT` : 64 601 valeurs uniques.
- `L4_DST_PORT` : 64 625 valeurs uniques.

Les adresses et les ports peuvent être associés à l'environnement de capture, à des machines ou à des services spécifiques.

Ils peuvent donc favoriser l'apprentissage de raccourcis plutôt que de comportements réellement généralisables.

Aucune fuite de données n'est démontrée par cette seule observation. Leur impact doit être évalué à l'aide de tests d'ablation et d'une validation adaptée.

### 7.2 Protocoles

`PROTOCOL` possède 255 valeurs distinctes.

`L7_PROTO` possède 86 valeurs distinctes dans l'analyse initiale. Une investigation a identifié 588 valeurs non entières dans le dataset complet :

- 561 associées à des flux Attack.
- 27 associées à des flux Benign.

Il ne faut pas convertir automatiquement `L7_PROTO` en entier sans définir une stratégie de représentation adaptée.

La colonne reste candidate, sous réserve de validation de son encodage.

### 7.3 Analyse des durées

Trois colonnes ont été étudiées :

- `FLOW_DURATION_MILLISECONDS`
- `DURATION_IN`
- `DURATION_OUT`

Résultats :

| Caractéristique | Valeurs nulles | Pourcentage | Maximum |
|---|---:|---:|---:|
| `FLOW_DURATION_MILLISECONDS` | 2 246 071 | 93,97 % | 4 294 965 |
| `DURATION_IN` | 2 248 448 | 94,07 % | 1 047 |
| `DURATION_OUT` | 2 251 011 | 94,17 % | 875 |

`FLOW_DURATION_MILLISECONDS` présente une concentration particulière de valeurs proches de 4 294 967.

Une investigation complémentaire a montré :

- 144 204 valeurs supérieures ou égales à 4 290 000.
- 144 202 valeurs supérieures ou égales à 4 294 000.
- 141 140 valeurs supérieures ou égales à 4 294 900.

Cette concentration est proche de la limite théorique \(2^{32}/1000\), ce qui suggère un possible artefact lié à une représentation ou à une conversion numérique.

Cette interprétation reste une hypothèse technique et non une cause définitivement démontrée.

**Décision actuelle :**

- `FLOW_DURATION_MILLISECONDS` est exclue de la configuration actuelle des 35 caractéristiques candidates.
- `DURATION_IN` et `DURATION_OUT` restent candidates malgré leur forte proportion de zéros. Leur utilité devra être évaluée dans les expérimentations.

Rapports associés :

- `R1/reports/duration_analysis.txt`
- `R1/reports/duration_uint32_investigation.txt`

### 7.4 Corrélations et redondances

Plusieurs relations ont été examinées sur le dataset complet.

| Variables | Résultat | Interprétation |
|---|---|---|
| `LONGEST_FLOW_PKT` / `MAX_IP_PKT_LEN` | Corrélation 1,0 et égalité exacte | Redondance confirmée |
| `ICMP_TYPE` / `ICMP_IPV4_TYPE` | Corrélation 1,0, égalité sur 29,15 % des lignes | Relation à investiguer |
| `OUT_BYTES` / `RETRANSMITTED_OUT_BYTES` | Corrélation 0,999980 | Très forte corrélation |
| `IN_BYTES` / `RETRANSMITTED_IN_BYTES` | Corrélation 0,999248 | Très forte corrélation |
| `MIN_TTL` / `MAX_TTL` | Corrélation 0,999950 | Très forte corrélation |
| `TCP_FLAGS` / `CLIENT_TCP_FLAGS` | Corrélation 0,990971 | À évaluer |
| `TCP_FLAGS` / `SERVER_TCP_FLAGS` | Corrélation 0,986979 | À évaluer |
| `OUT_BYTES` / `OUT_PKTS` | Corrélation 0,970138 | À évaluer |

Une corrélation élevée ne signifie pas nécessairement que deux variables sont interchangeables.

La paire `LONGEST_FLOW_PKT` et `MAX_IP_PKT_LEN` présente une égalité exacte sur toutes les lignes analysées. `MAX_IP_PKT_LEN` est donc exclue des caractéristiques candidates.

Les autres relations restent à étudier par des analyses complémentaires et des tests d'ablation.

### 7.5 Débits et débordements uint32

Un audit spécifique a été réalisé sur les colonnes :

- `SRC_TO_DST_AVG_THROUGHPUT`
- `DST_TO_SRC_AVG_THROUGHPUT`

L'objectif était de vérifier leur relation avec les volumes de données et d'identifier d'éventuels débordements numériques.

Pour les flux de durée inférieure ou égale à une milliseconde, l'audit a notamment comparé les débits à `IN_BYTES × 8000` et `OUT_BYTES × 8000`.

| Indicateur | `SRC_TO_DST_AVG_THROUGHPUT` | `DST_TO_SRC_AVG_THROUGHPUT` |
|---|---:|---:|
| Égalité avec le calcul attendu | 1 808 106 (75,64 %) | 1 787 359 (74,78 %) |
| Valeurs supérieures ou égales à 2³¹ | 378 | 6 415 |
| Valeurs supérieures ou égales à 4 milliards | 26 | 1 199 |
| Cas où un dépassement de 2³² est possible | 898 | 61 505 |
| Wrap-around confirmé modulo 2³² | 128 | 24 979 |

Les cas confirmés sont répartis entre plusieurs catégories, notamment Benign et certaines familles d'attaques.

Ces observations indiquent que les deux caractéristiques peuvent contenir des valeurs affectées par un débordement numérique.

**Décision actuelle :** les deux caractéristiques restent dans la configuration candidate, mais leur traitement final doit être validé avec l'équipe. Aucune correction automatique ni suppression définitive n'a été appliquée.

Rapport associé :

`R1/reports/uint32_full_dataset/report.md`

### 7.6 DNS TTL

La caractéristique `DNS_TTL_ANSWER` a également été auditée.

Résultats :

- 14 valeurs supérieures à \(2^{31}-1\).
- 194 valeurs supérieures à sept jours.
- La valeur 851 973 apparaît 139 fois.
- La médiane est égale à zéro.
- Le 90e et le 99e percentile sont égaux à 60.

Ces résultats indiquent une distribution très asymétrique et la présence de valeurs atypiques.

Les valeurs dépassant les seuils étudiés ne doivent pas être supprimées ou remplacées automatiquement. Leur signification doit être vérifiée avant toute transformation.

`DNS_TTL_ANSWER` reste candidate dans la configuration actuelle.

### 7.7 Caractéristiques provisoirement exclues

La configuration actuelle comporte 35 caractéristiques candidates sur les 43 caractéristiques explicatives originales.

Les huit exclusions provisoires sont :

| Caractéristique | Justification |
|---|---|
| `IPV4_SRC_ADDR` | Identifiant d'environnement potentiel et cardinalité élevée |
| `IPV4_DST_ADDR` | Identifiant d'environnement potentiel et cardinalité élevée |
| `DNS_QUERY_ID` | Identifiant de requête, à risque de mémorisation |
| `MAX_IP_PKT_LEN` | Égalité exacte avec `LONGEST_FLOW_PKT` |
| `FLOW_DURATION_MILLISECONDS` | Distribution atypique proche d'une limite uint32 |
| `DST_TO_SRC_SECOND_BYTES` | Valeurs extrêmes et comportement numérique suspect |
| `SRC_TO_DST_SECOND_BYTES` | Valeurs extrêmes et comportement numérique suspect |
| `ICMP_TYPE` | Exclusion provisoire au profit de `ICMP_IPV4_TYPE` |

Ces exclusions constituent la configuration de travail actuelle. Elles ne représentent pas toutes des décisions définitives de sélection de modèle.

### 7.8 Absence de timestamp

Aucune colonne d'horodatage n'a été identifiée dans le CSV ou dans la documentation étudiée.

Les colonnes de durée décrivent des durées de flux, et non des dates.

Un découpage chronologique train/test ne peut donc pas être réalisé à partir des informations actuellement disponibles.

---

## 8. Configuration des caractéristiques

La configuration commune est définie dans :

`conf/features.yaml`

Elle contient deux listes distinctes, qui répondent à des objectifs différents.

### 8.1 `features` — 35 caractéristiques candidates

```yaml
features:
  - CLIENT_TCP_FLAGS
  - DNS_QUERY_TYPE
  - DNS_TTL_ANSWER
  - DST_TO_SRC_AVG_THROUGHPUT
  - DURATION_IN
  - DURATION_OUT
  - FTP_COMMAND_RET_CODE
  - ICMP_IPV4_TYPE
  - IN_BYTES
  - IN_PKTS
  - L4_DST_PORT
  - L4_SRC_PORT
  - L7_PROTO
  - LONGEST_FLOW_PKT
  - MAX_TTL
  - MIN_IP_PKT_LEN
  - MIN_TTL
  - NUM_PKTS_1024_TO_1514_BYTES
  - NUM_PKTS_128_TO_256_BYTES
  - NUM_PKTS_256_TO_512_BYTES
  - NUM_PKTS_512_TO_1024_BYTES
  - NUM_PKTS_UP_TO_128_BYTES
  - OUT_BYTES
  - OUT_PKTS
  - PROTOCOL
  - RETRANSMITTED_IN_BYTES
  - RETRANSMITTED_IN_PKTS
  - RETRANSMITTED_OUT_BYTES
  - RETRANSMITTED_OUT_PKTS
  - SERVER_TCP_FLAGS
  - SHORTEST_FLOW_PKT
  - SRC_TO_DST_AVG_THROUGHPUT
  - TCP_FLAGS
  - TCP_WIN_MAX_IN
  - TCP_WIN_MAX_OUT
```

Cette liste représente les caractéristiques candidates communes aux expérimentations.

Leur encodage, leur normalisation et leur sélection finale restent à définir avec R2 et R3.

### 8.2 `split_hash` — 32 caractéristiques

La liste `split_hash` contient les 32 caractéristiques utilisées pour construire la signature de regroupement destinée à la séparation des données.

Elle exclut les trois colonnes suivantes :

- `L4_SRC_PORT`
- `L4_DST_PORT`
- `ICMP_IPV4_TYPE`

L'objectif est de construire des groupes de flux partageant les mêmes valeurs sur les caractéristiques retenues, afin d'aider à prévenir la répartition de vecteurs similaires entre plusieurs partitions.

**Important :** `split_hash` n'est pas une seconde liste de caractéristiques d'entraînement. Elle est destinée au mécanisme de regroupement et de séparation des données.

La configuration est versionnée dans Git afin que les membres du groupe utilisent une définition commune.

---

## 9. Scripts et rapports d'analyse

Les scripts R1 sont regroupés dans `R1/scripts/`.

Les résultats générés sont conservés dans `R1/reports/`.

### 9.1 Scripts d'exploration générale

| Script | Rôle |
|---|---|
| `create_sample.py` | Génération d'un échantillon de données |
| `profile_features.py` | Profil statistique des caractéristiques |
| `audit_correlations.py` | Analyse exploratoire des corrélations |
| `check_correlations.py` | Vérification de corrélations ciblées |
| `check_rates.py` | Investigation des valeurs de `L7_PROTO` |
| `investigate_flags.py` | Analyse des indicateurs TCP |
| `investigate_pairs.py` | Investigation de relations entre variables |
| `generate_dataset_schema.py` | Génération du schéma descriptif du dataset |

### 9.2 Scripts d'analyse des données Benign et de l'autoencodeur

| Script | Rôle |
|---|---|
| `create_ae_normal_v1_raw.py` | Création de l'échantillon Benign brut |
| `review_ae_features.py` | Revue des caractéristiques candidates |
| `check_ae_feature_definitions.py` | Vérification des définitions de caractéristiques |
| `finalize_ae_candidates.py` | Préparation de la revue des caractéristiques candidates |
| `ae_benign_correlations.py` | Corrélations sur le trafic Benign |
| `analyze_ae_ranges.py` | Analyse des plages numériques |
| `investigate_ae_outliers.py` | Investigation des valeurs atypiques |
| `analyze_ae_sample_duplicates.py` | Analyse des répétitions dans l'échantillon |
| `investigate_large_duplicate_groups.py` | Analyse des groupes de doublons importants |

### 9.3 Scripts d'analyse des anomalies numériques

| Script | Rôle |
|---|---|
| `investigate_durations.py` | Analyse des caractéristiques de durée |
| `check_uint32_values.py` | Audit des débits et des valeurs uint32 |

### 9.4 Principaux rapports et livrables

| Fichier | Contenu |
|---|---|
| `R1/schema/dataset_schema.csv` | Schéma descriptif des 45 colonnes |
| `feature_quality_profile.csv` | Profil de qualité des caractéristiques |
| `audit_correlations.txt` | Résultats de l'audit exploratoire |
| `check_correlations.txt` | Corrélations ciblées |
| `check_rates.txt` | Investigation des valeurs de protocole |
| `investigate_flags.txt` | Analyse des flags |
| `investigate_pairs.txt` | Analyse de paires de caractéristiques |
| `duration_analysis.txt` | Distribution des durées |
| `duration_uint32_investigation.txt` | Investigation des durées proches de la limite uint32 |
| `uint32_full_dataset/report.md` | Audit des débits et DNS TTL |
| `ae_feature_review.txt` | Revue préliminaire des caractéristiques |
| `ae_feature_definitions.txt` | Définitions des caractéristiques |
| `ae_benign_correlations.txt` | Corrélations sur le trafic normal |
| `ae_numeric_ranges.csv` | Plages numériques |
| `ae_outlier_investigation.txt` | Analyse des valeurs atypiques |
| `ae_sample_duplicates.txt` | Analyse des répétitions de l'échantillon |
| `ae_large_duplicate_groups.txt` | Groupes de répétitions les plus importants |
| `ae_normal_v1_raw_validation.txt` | Validation de l'échantillon brut |
| `ae_candidate_selection.csv` | Résultats de sélection des caractéristiques candidates |
| `r3_resource_baseline.txt` | Informations de référence sur les ressources |

Les rapports constituent des résultats d'investigation et de traçabilité. Ils ne représentent pas tous des décisions définitives de prétraitement.

---

## 10. Préparation des données et coordination avec R2 et R3

### 10.1 Coordination avec R2 — Apprentissage supervisé

R2 est responsable de la génération du mapping des labels et des ensembles de données.

Le mapping attendu comprend les champs suivants :

```text
row_id
y_bin
y_fam
y_fam_id
split
```

Responsabilités de R2 :

- Définition des cibles binaires et multiclasses.
- Génération des identifiants des familles d'attaques.
- Création des partitions train, validation et test.
- Utilisation de `split_hash` et du seed convenu.
- Vérification de la cohérence de la séparation.
- Documentation des métriques et de la distribution des classes.

Responsabilités de R1 :

- Préserver les données originales.
- Fournir une colonne `row_id` stable dans les données préparées.
- Garantir la correspondance entre les lignes et le mapping de R2.
- Appliquer les jointures nécessaires après validation du mapping.
- Préparer les livrables convenus avec le groupe.

Le `row_id` doit être une véritable colonne du fichier préparé et non uniquement un index Pandas temporaire.

Il doit rester stable entre les différentes étapes du pipeline. Il ne doit pas être inclus dans les caractéristiques utilisées pour l'apprentissage ni dans le calcul de `split_hash`.

### 10.2 Coordination avec R3 — Détection d'anomalies

L'approche de R3 repose sur l'apprentissage du comportement normal à partir du trafic Benign.

La préparation finale doit prendre en compte :

- La sélection des flux Benign.
- La configuration finale des caractéristiques.
- L'encodage des variables catégorielles.
- Le traitement des valeurs atypiques.
- La normalisation adaptée aux distributions.
- La séparation entraînement, validation et test.
- La conservation des données d'attaque pour l'évaluation.

La version finale `ae_normal_v1` doit respecter le protocole de séparation convenu avec R3. Les données utilisées pour l'apprentissage normal ne doivent pas intégrer de lignes réservées à la validation ou au test.

### 10.3 Échantillon brut préliminaire transmis à R3

Un premier échantillon Benign-only a été généré pour faciliter le développement de l'autoencodeur.

| Propriété | Valeur |
|---|---|
| Fichier | `ae_normal_v1_raw.csv` |
| Source | NF-UNSW-NB15-v2 |
| Lignes exportées | 500 000 |
| Caractéristiques | 35 |
| Seed | 42 |
| Valeurs manquantes | 0 |
| Valeurs infinies | 0 |
| Taille | 58,41 MB |
| SHA-256 | `79b189c1b9941a3334809aa6770413861a8c2334c8e09e22e5de70f23849c1aa` |

Analyse des répétitions :

- 469 832 vecteurs uniques.
- 23 206 groupes répétés.
- 53 374 lignes appartiennent à des groupes répétés.
- 30 168 lignes supplémentaires dues aux répétitions.
- Groupe le plus important : 652 lignes.

Les groupes les plus importants correspondent notamment à des flux UDP/DNS courts, avec le port destination 53.

Ces répétitions ne sont pas automatiquement considérées comme des erreurs ou des observations à supprimer.

**Statut : échantillon brut préliminaire.**

Aucune normalisation, aucun encodage définitif et aucun split final n'ont été appliqués. La sélection définitive des caractéristiques et le traitement des répétitions restent à valider avec R3.

---

## 11. Environnement technique et reproductibilité

### 11.1 Dépendances R1

Les dépendances déclarées dans `R1/requirements.txt` sont :

```text
pandas
numpy
```

### 11.2 Installation

Depuis la racine du dépôt :

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r R1/requirements.txt
```

### 11.3 Emplacement attendu du dataset

Le fichier CSV original doit être accessible à l'emplacement suivant :

```text
datasets/NF-UNSW-NB15-v2/raw/extracted/
fe6cb615d161452c_MOHANAD_A4706/data/NF-UNSW-NB15-v2.csv
```

### 11.4 Exécution des scripts

Les scripts doivent être lancés depuis la racine du dépôt.

Exemples :

```bash
python3 R1/scripts/audit_correlations.py
python3 R1/scripts/check_correlations.py
python3 R1/scripts/check_rates.py
python3 R1/scripts/investigate_flags.py
python3 R1/scripts/investigate_pairs.py
python3 R1/scripts/investigate_durations.py
python3 R1/scripts/generate_dataset_schema.py
```

Pour l'audit uint32 :

```bash
python3 R1/scripts/check_uint32_values.py \
datasets/NF-UNSW-NB15-v2/raw/extracted/fe6cb615d161452c_MOHANAD_A4706/data/NF-UNSW-NB15-v2.csv \
R1/reports/uint32_full_dataset
```

Les scripts peuvent nécessiter plusieurs minutes et une quantité de mémoire importante lorsqu'ils analysent l'intégralité du dataset.

Les rapports produits doivent être conservés afin de permettre la vérification des résultats.

Pour une reproductibilité complète, les versions des bibliothèques, les paramètres d'exécution et les seeds doivent également être documentés avec chaque livrable.

---

## 12. État d'avancement

### 12.1 Travaux réalisés

- [x] Comparaison des datasets candidats.
- [x] Sélection de NF-UNSW-NB15-v2.
- [x] Téléchargement et extraction du dataset.
- [x] Vérification du manifeste SHA-1.
- [x] Inspection du schéma et de la documentation.
- [x] Analyse de la distribution des classes.
- [x] Contrôle des valeurs manquantes et infinies.
- [x] Audit des lignes entièrement dupliquées.
- [x] Analyse des répétitions de vecteurs de caractéristiques.
- [x] Vérification des groupes présentant des labels binaires différents.
- [x] Analyse des corrélations et redondances.
- [x] Investigation de `L7_PROTO`.
- [x] Analyse des durées.
- [x] Audit uint32 des caractéristiques de débit.
- [x] Investigation des valeurs DNS TTL atypiques.
- [x] Définition d'une configuration de 35 caractéristiques candidates.
- [x] Définition de la liste `split_hash` de 32 caractéristiques.
- [x] Génération du schéma descriptif des 45 colonnes.
- [x] Création de scripts et de rapports d'analyse.
- [x] Génération d'un échantillon Benign brut préliminaire.
- [x] Validation technique de cet échantillon.
- [x] Transmission de l'échantillon préliminaire à R3.

### 12.2 Travaux restant à réaliser

- [ ] Valider avec l'équipe le traitement des anomalies uint32.
- [ ] Définir le traitement final des valeurs DNS TTL.
- [ ] Valider les exclusions et les caractéristiques candidates.
- [ ] Étudier l'impact des IP et des ports par ablation.
- [ ] Vérifier les types de colonnes sur l'intégralité du dataset.
- [ ] Définir le schéma de données commun avec R2 et R3.
- [ ] Intégrer et vérifier le mapping de split produit par R2.
- [ ] Construire le pipeline final de préparation.
- [ ] Produire les livrables définitifs destinés à R2.
- [ ] Finaliser `ae_normal_v1` après validation de R3.
- [ ] Valider le format CSV/Parquet et l'intégration HDFS/Spark.
- [ ] Documenter les versions logicielles et les paramètres de reproductibilité.

---

## 13. Limites et décisions en attente

Les analyses réalisées représentent une phase d'audit et de préparation, et non un pipeline définitif de prétraitement.

Les précautions suivantes doivent être respectées :

1. Les caractéristiques candidates ne sont pas toutes définitivement validées pour les modèles.
2. Les valeurs atypiques ne doivent pas être corrigées automatiquement sans justification.
3. Les répétitions de vecteurs ne doivent pas être supprimées sans analyse de leur signification.
4. Les variables corrélées ne sont pas nécessairement interchangeables.
5. Les résultats obtenus sur un échantillon Benign ne remplacent pas les analyses réalisées sur le dataset complet.
6. Le split final doit être cohérent avec le mapping commun produit par R2.
7. Les performances mesurées sur ce dataset ne garantissent pas une généralisation à tous les environnements réseau.
8. L'absence de timestamp limite les possibilités de séparation temporelle.
9. Les types détectés sur un échantillon ne doivent pas être considérés comme un schéma définitif avant vérification globale.
10. Les anomalies numériques identifiées doivent être interprétées avant toute correction ou suppression.

Les décisions finales doivent être partagées et validées avec les membres responsables des expérimentations.

---

## 14. Sources et références

1. University of Queensland — Machine Learning-Based NIDS Datasets :
   https://www.cyber.uq.edu.au/project/machine-learning-based-nids-datasets

2. Sarhan, Layeghy et Portmann — *Towards a Standard Feature Set for Network Intrusion Detection System Datasets*, 2022 :
   https://doi.org/10.1007/s11036-021-01843-0

3. University of New Brunswick — CIC-IDS2017 :
   https://www.unb.ca/cic/datasets/ids-2017.html

4. UQ Research Data Manager — NF-UNSW-NB15-v2 :
   https://rdm.uq.edu.au/

**Note sur la licence :** les conditions de réutilisation du dataset doivent être respectées. Les restrictions d'utilisation commerciale indiquées par la source doivent être vérifiées avant toute réutilisation concernée. Les travaux scientifiques associés au dataset doivent être cités.

---

**Responsabilité : R1 — Sélection, exploration, audit et préparation des données.**
