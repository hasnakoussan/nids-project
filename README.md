# NIDS à grande échelle (Big Data + ML)

Cluster Hadoop/YARN/Spark en conteneurs Docker, pour la détection d'intrusions sur CSE-CIC-IDS2018.

## Prérequis
- Linux (ou VM Ubuntu) avec Docker Engine et Docker Compose
- 8 Go de RAM minimum, 40 Go de disque libre

## Démarrage
    git clone https://github.com/hasnakoussan/nids-project.git
    cd nids-project/docker
    mkdir -p ../work
    docker compose build
    docker compose up -d --scale worker=1

## Interfaces web
- HDFS : http://localhost:9870
- YARN : http://localhost:8088
- Historique Spark : http://localhost:18080
- JupyterLab : http://localhost:8888

## Arrêt
    docker compose down

## Règles
- Ne jamais commiter de données (CSV, Parquet) ni de jetons.
- Une branche par fonctionnalité, merge via pull request.
