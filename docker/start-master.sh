#!/bin/bash
[ -d /data/nn/current ] || hdfs namenode -format -force
hdfs --daemon start namenode
yarn --daemon start resourcemanager
mapred --daemon start historyserver
sleep 10
hdfs dfs -mkdir -p /spark-logs
exec jupyter lab --ip=0.0.0.0 --allow-root --no-browser --notebook-dir=/work
