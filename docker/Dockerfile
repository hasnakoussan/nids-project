FROM ubuntu:22.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    openjdk-11-jdk-headless python3 python3-pip curl ssh procps \
    && rm -rf /var/lib/apt/lists/*

ARG HADOOP_VERSION=3.3.6
ARG SPARK_VERSION=3.5.1
RUN curl -fsSL https://archive.apache.org/dist/hadoop/common/hadoop-$HADOOP_VERSION/hadoop-$HADOOP_VERSION.tar.gz \
    | tar -xz -C /opt && ln -s /opt/hadoop-$HADOOP_VERSION /opt/hadoop
RUN curl -fsSL https://archive.apache.org/dist/spark/spark-$SPARK_VERSION/spark-$SPARK_VERSION-bin-hadoop3.tgz \
    | tar -xz -C /opt && ln -s /opt/spark-$SPARK_VERSION-bin-hadoop3 /opt/spark

# PyTorch est volontairement absent : ajouté en phase 4
RUN pip3 install --no-cache-dir pyspark==$SPARK_VERSION numpy pandas pyarrow \
    scikit-learn jupyterlab mlflow

ENV JAVA_HOME=/usr/lib/jvm/java-11-openjdk-amd64 \
    HADOOP_HOME=/opt/hadoop SPARK_HOME=/opt/spark \
    HADOOP_CONF_DIR=/opt/hadoop/etc/hadoop \
    PATH=$PATH:/opt/hadoop/bin:/opt/hadoop/sbin:/opt/spark/bin \
    HDFS_NAMENODE_USER=root HDFS_DATANODE_USER=root HDFS_SECONDARYNAMENODE_USER=root \
    YARN_RESOURCEMANAGER_USER=root YARN_NODEMANAGER_USER=root

COPY conf/ /opt/hadoop/etc/hadoop/
COPY spark-defaults.conf /opt/spark/conf/
COPY start-master.sh start-worker.sh /opt/
RUN chmod +x /opt/start-*.sh
