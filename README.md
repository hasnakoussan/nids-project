# NIDS à grande échelle (Big Data + ML)

Détection d'anomalies et d'intrusions réseau sur CSE-CIC-IDS2018, avec un cluster
Hadoop (HDFS + YARN) et Spark en conteneurs Docker.

> Statut : phase 1 validée (cluster testé avec 1, 2 et 3 workers ; 3 workers par défaut).

## 1. Prérequis

| Ressource | Minimum | Confortable |
|---|---|---|
| OS | Ubuntu 22.04 / 24.04 (VM ou machine) | idem |
| RAM | 8 Go | 12 Go ou plus |
| vCPU | 2 | 4 ou plus |
| Disque libre | 40 Go | 60 Go |
| Workers conseillés | 1 | 2 ou plus |
| Réseau | ~2 Go à télécharger pour le build | |

Chaque worker : 1 cœur, 3 Go de mémoire YARN, conteneur plafonné à 3,3 Go.
Le master est plafonné à 2,8 Go. Avec 8 Go de RAM : 1 worker.

## 2. Installer les outils (VM vide)

    sudo apt update && sudo apt -y upgrade
    sudo apt install -y curl git htop unzip open-vm-tools
    curl -fsSL https://get.docker.com | sudo sh
    sudo usermod -aG docker $USER

Se déconnecter puis se reconnecter (sinon : "permission denied" sur Docker), puis vérifier :

    docker version
    docker compose version

## 3. Récupérer le projet

Le dépôt est privé : accepter l'invitation de collaborateur reçue par email.
Créer son propre jeton GitHub (Settings > Developer settings > Tokens classic, droit "repo").
Ne jamais le partager ni le commiter.

    git config --global user.name "Prénom Nom"
    git config --global user.email "email@exemple.com"
    git config --global credential.helper store
    git clone https://github.com/hasnakoussan/nids-project.git
    cd nids-project

Git demande le username, puis le jeton à la place du mot de passe.

## 4. Construire l'image (une seule fois)

    cd docker
    mkdir -p ../work
    docker compose build

Durée : 5 à 15 minutes (~2 Go téléchargés). Si le téléchargement de Hadoop ou Spark
est coupé (erreur "exit code: 2"), relancer simplement la commande.

## 5. Démarrer le cluster

    docker compose up -d --scale worker=3
    docker compose ps

Attendre 45 secondes (démarrage du NameNode et du ResourceManager), puis vérifier :

    docker compose exec master hdfs dfsadmin -safemode get
    docker compose exec master hdfs dfsadmin -report | grep -i "live datanodes"
    docker compose exec master yarn node -list

Attendu : "Safe mode is OFF", "Live datanodes (1)", 1 nœud RUNNING.

## 6. Tester Spark sur YARN

    docker compose exec master spark-submit --master yarn --deploy-mode client \
      --num-executors 1 --executor-cores 1 --executor-memory 1500m \
      /opt/spark/examples/src/main/python/pi.py 100 2>&1 | grep -E "Pi is roughly|ERROR|Exception"

Attendu : une ligne "Pi is roughly 3.14...".

## 7. Interfaces web

Remplacer <IP> par l'adresse de la VM (commande : hostname -I).

- HDFS : http://<IP>:9870
- YARN : http://<IP>:8088
- Historique Spark : http://<IP>:18080
- JupyterLab : http://<IP>:8888

## 8. Changer le nombre de workers

    docker compose up -d --scale worker=2

Chaque worker : 1 cœur, 3 Go YARN, plafond Docker 3,3 Go. Avec peu de RAM, rester à 1 worker.
Adapter --num-executors (ou spark.executor.instances dans docker/spark-defaults.conf)
au nombre de workers.

## 9. Arrêter

    docker compose down        # arrête les conteneurs (les métadonnées HDFS restent)
    docker compose down -v     # supprime aussi les volumes (HDFS remis à zéro)

Après une modification de docker/conf/ ou de docker/spark-defaults.conf :

    docker compose down
    docker compose build
    docker compose up -d --scale worker=3

## 10. Problèmes fréquents

| Symptôme | Cause probable | Solution |
|---|---|---|
| permission denied sur docker.sock | groupe docker non actif | se reconnecter (ou newgrp docker) |
| "Retrying connect to server ... 8032" ou Total Nodes:0 | ResourceManager pas encore démarré | attendre 45 s après le up, puis relancer |
| "Name node is in safe mode" | job lancé trop tôt après le démarrage | attendre 45 s ; vérifier : hdfs dfsadmin -safemode get |
| Job Spark bloqué ("has not accepted any resources") | mémoire YARN insuffisante pour AM + executor | vérifier yarn.nodemanager.resource.memory-mb (3072) et mem_limit du worker (3300m) |
| 0 NodeManager dans yarn node -list | worker pas démarré ou RAM insuffisante | docker compose logs worker |
| Conteneur tué (exit 137) | limite mémoire dépassée | docker stats, réduire la charge |
| Build : "exit code: 2" sur Hadoop/Spark | téléchargement coupé | relancer docker compose build |

## 11. Structure du dépôt

    docker/        Dockerfile, docker-compose.yml, configs Hadoop/Spark, scripts de démarrage
    conf/          configuration du projet (features, mapping des familles)
    src/           code : etl/, models/, eval/, bench/
    notebooks/     exploration et expériences
    results/       métriques et figures (petits fichiers)
    report/        rapport et diapositives
    work/          dossier de travail monté dans le master (non versionné)

## 12. Règles d'équipe

- Jamais de données (CSV, Parquet) ni de jetons dans Git.
- Une branche par fonctionnalité, fusion par pull request.
- Les jeux de données sont téléchargés séparément (voir la section données du guide).

## 13. Mesures de validation (phase 1)

| Configuration | Résultat |
|---|---|
| 1 worker | SparkPi OK, 1 executor |
| 2 workers | SparkPi OK, 2 executors, 2 DataNodes + 2 NodeManagers |
| 3 workers | SparkPi OK, 3 executors répartis sur les 3 nœuds |

RAM réelle (docker stats) : master ~0,8 Go au repos (1,2 Go sous charge),
chaque worker ~0,35 Go au repos (0,6 à 0,8 Go sous charge).
VM de 14 Go à 3 workers : ~3,7 Go utilisés, swap à 0.

Réglage par défaut : spark.executor.instances = 3 (docker/spark-defaults.conf).
Pour 1 ou 2 workers, adapter --scale worker=N et passer --num-executors N à spark-submit.

## Environnement Python et dépendances (R4)

Le fichier `requirements.txt` contient les dépendances destinées à l'environnement Docker du projet.

### Versions de référence

- Ubuntu 22.04
- Python 3.10
- Java 11
- Hadoop 3.3.6
- Spark 3.5.1
- NumPy 1.26.4
- Scikit-learn 1.6.1
- PyTorch 2.9.1+cpu

L'installation de PyTorch CPU utilise l'index officiel PyTorch.

L'utilisation de l'environnement Docker est recommandée afin de garantir la cohérence des dépendances entre le driver Spark et les workers.

### Compatibilité des modèles R3

Les modèles R3 initiaux ont été entraînés avec des versions différentes de Python, NumPy et scikit-learn.

Afin d'éviter les problèmes de compatibilité, le réentraînement des modèles dans l'environnement Docker est prévu en conservant le dataset, le split officiel et la graine 42.

Les nouveaux artefacts seront évalués et comparés aux résultats de référence de R3 avant leur intégration dans le pipeline distribué.

Les datasets et les modèles entraînés doivent rester en dehors du dépôt Git.
