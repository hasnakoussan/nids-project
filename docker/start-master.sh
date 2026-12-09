#!/bin/bash
[ -d /data/nn/current ] || hdfs namenode -format -force
hdfs --daemon start namenode
yarn --daemon start resourcemanager
mapred --daemon start historyserver
sleep 10
hdfs dfs -mkdir -p /spark-logs

# Start Spark History Server
export SPARK_HISTORY_OPTS="-Dspark.history.fs.logDirectory=hdfs://master:9000/spark-logs -Dspark.history.ui.port=18080"
SPARK_DAEMON_MEMORY=512m /opt/spark/sbin/start-history-server.sh

exec jupyter lab --ip=0.0.0.0 --allow-root --no-browser --notebook-dir=/work
