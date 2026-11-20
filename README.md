# NIDS à grande échelle (Big Data + ML)

Détection d'anomalies et d'intrusions réseau sur CSE-CIC-IDS2018, avec un cluster
Hadoop (HDFS + YARN) et Spark en conteneurs Docker.

> Statut : fichiers du cluster écrits ; build et test SparkPi en cours de validation (phase 1).

## 1. Prérequis

| Ressource | Minimum | Confortable |
|---|---|---|
| OS | Ubuntu 22.04 / 24.04 (VM ou machine) | idem |
| RAM | 6-8 Go | 10 Go ou plus |
| vCPU | 2 | 4 ou plus |
| Disque libre | 40 Go | 60 Go |
| Workers conseillés | 1 | 2 ou plus |
| Réseau | ~2 Go à télécharger pour le build | |

## 2. Installer les outils (VM vide)

    sudo apt update && sudo apt -y upgrade
    sudo apt install -y curl git htop unzip open-vm-tools
    curl -fsSL https://get.docker.com | sudo sh
    sudo usermod -aG docker $USER

Se déconnecter puis se reconnecter (sinon : "permission denied" sur Docker), puis vérifier :

    docker version
    docker compose version

## 3. Récupérer le projet

Le dépôt est privé : demander à être ajouté comme collaborateur.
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

## 5. Démarrer le cluster

    docker compose up -d --scale worker=1
    docker compose ps

Attendre environ 30 secondes, puis vérifier :

    docker compose exec master hdfs dfsadmin -report | head -20
    docker compose exec master yarn node -list

Attendu : 1 DataNode vivant et 1 NodeManager RUNNING.

## 6. Tester Spark sur YARN

    docker compose exec master spark-submit --master yarn --deploy-mode client \
      --num-executors 1 --executor-cores 1 --executor-memory 1500m \
      /opt/spark/examples/src/main/python/pi.py 100

Attendu : une ligne "Pi is roughly 3.14...".

## 7. Interfaces web

Remplacer <IP> par l'adresse de la VM (commande : hostname -I).

- HDFS : http://<IP>:9870
- YARN : http://<IP>:8088
- Historique Spark : http://<IP>:18080
- JupyterLab : http://<IP>:8888

## 8. Changer le nombre de workers

    docker compose up -d --scale worker=2

Chaque worker : 1 cœur, ~2,9 Go de RAM max. Avec peu de RAM, rester à 1 worker.
Penser à régler spark.executor.instances dans docker/spark-defaults.conf (ou --num-executors).

## 9. Arrêter

    docker compose down        # arrête les conteneurs (les données HDFS restent)
    docker compose down -v     # supprime aussi les volumes (HDFS remis à zéro)

## 10. Problèmes fréquents

| Symptôme | Cause probable | Solution |
|---|---|---|
| permission denied sur docker.sock | groupe docker non actif | se reconnecter (ou newgrp docker) |
| 0 NodeManager dans yarn node -list | worker pas démarré ou RAM insuffisante | docker compose logs worker |
| Job Spark bloqué en ACCEPTED | ressources YARN insuffisantes | vérifier la RAM, réduire les executors |
| Conteneur tué (exit 137) | limite mémoire dépassée | docker stats, réduire la charge |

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
