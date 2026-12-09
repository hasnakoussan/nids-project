
FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive

# Installation des dependances systeme
RUN apt-get update && apt-get install -y --no-install-recommends \
    openjdk-11-jdk-headless python3 python3-pip curl ssh procps \
    && rm -rf /var/lib/apt/lists/*

# Versions Hadoop et Spark
ARG HADOOP_VERSION=3.3.6
ARG SPARK_VERSION=3.5.1

# Installation Hadoop
RUN curl -fsSL https://archive.apache.org/dist/hadoop/common/hadoop-$HADOOP_VERSION/hadoop-$HADOOP_VERSION.tar.gz \
    | tar -xz -C /opt && ln -s /opt/hadoop-$HADOOP_VERSION /opt/hadoop

# Installation Spark
RUN curl -fsSL https://archive.apache.org/dist/spark/spark-$SPARK_VERSION/spark-$SPARK_VERSION-bin-hadoop3.tgz \
    | tar -xz -C /opt && ln -s /opt/spark-$SPARK_VERSION-bin-hadoop3 /opt/spark

# Installation de PyTorch CPU
RUN python3 -m pip install --no-cache-dir \
    torch==2.9.1+cpu \
    --index-url https://download.pytorch.org/whl/cpu

# Installation des dependances Python
COPY requirements.txt /opt/requirements.txt

RUN python3 -m pip install --no-cache-dir \
    -r /opt/requirements.txt \
    && python3 -m pip check

# Variables d'environnement
ENV JAVA_HOME=/usr/lib/jvm/java-11-openjdk-amd64 \
    HADOOP_HOME=/opt/hadoop SPARK_HOME=/opt/spark \
    HADOOP_CONF_DIR=/opt/hadoop/etc/hadoop \
    PATH=$PATH:/opt/hadoop/bin:/opt/hadoop/sbin:/opt/spark/bin \
    PYSPARK_PYTHON=python3 \
    PYSPARK_DRIVER_PYTHON=python3 \
    HDFS_NAMENODE_USER=root HDFS_DATANODE_USER=root HDFS_SECONDARYNAMENODE_USER=root \
    YARN_RESOURCEMANAGER_USER=root YARN_NODEMANAGER_USER=root

# Configuration Hadoop et Spark
COPY docker/conf/ /opt/hadoop/etc/hadoop/
COPY docker/spark-defaults.conf /opt/spark/conf/

# Scripts de demarrage
COPY docker/start-master.sh docker/start-worker.sh /opt/

RUN chmod +x /opt/start-*.sh
