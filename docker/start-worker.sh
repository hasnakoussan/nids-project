#!/bin/bash
hdfs --daemon start datanode
yarn --daemon start nodemanager
sleep 5
exec tail -F /opt/hadoop/logs/*.log
