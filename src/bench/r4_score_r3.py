
import argparse
import json
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark import SparkFiles


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)

    parser.add_argument(
        "--models-dir",
        default="/work/models/r3_docker/run_v1"
    )

    parser.add_argument(
        "--split",
        choices=["train", "val", "test", "all"],
        default="val"
    )

    parser.add_argument("--partitions", type=int, default=12)
    parser.add_argument("--limit", type=int, default=0)

    args = parser.parse_args()

    spark = (
        SparkSession.builder
        .appName("NIDS-R4-Distributed-Scoring")
        .config("spark.sql.execution.arrow.maxRecordsPerBatch", "4096")
        .getOrCreate()
    )

    try:
        sc = spark.sparkContext
        sc.setLogLevel("WARN")

        models = Path(args.models_dir)

        # Read model metadata
        with open(models / "run.json") as f:
            run = json.load(f)

        features = run["features"]

        if_threshold = run["thresholds"]["if"]["threshold_99"]
        ae_threshold = run["thresholds"]["ae"]["threshold_99"]

        # Distribute model files to workers
        for filename in [
            "iso.pkl",
            "ae.npz",
            "preprocessing.npz"
        ]:
            sc.addFile((models / filename).resolve().as_uri())

        print("[R4] Model files registered")
        print("[R4] Features:", len(features))
        print("[R4] IF threshold:", if_threshold)
        print("[R4] AE threshold:", ae_threshold)

        # Load dataset from HDFS
        df = spark.read.parquet(args.input)

        if args.split != "all":
            df = df.filter(F.col("split") == args.split)

        if args.limit > 0:
            df = df.orderBy("row_id").limit(args.limit)

        df = df.select(
            "row_id", "split", "Label", "Attack", *features
        ).repartition(args.partitions)

        # Distributed scoring function
        def score_partition(iterator):

            import numpy as np
            import torch
            from src.scoring import AnomalyScorer

            torch.set_num_threads(1)

            # Load models once per partition
            scorer = AnomalyScorer(
                SparkFiles.get("iso.pkl"),
                SparkFiles.get("ae.npz"),
                SparkFiles.get("preprocessing.npz"),
                input_dim=len(features),
                if_threshold=if_threshold,
                ae_threshold=ae_threshold
            )

            for pdf in iterator:

                X = pdf[features].to_numpy(
                    dtype="float32"
                )

                if not np.isfinite(X).all():
                    raise ValueError("Invalid input features")

                scores = scorer.score_batch(X)

                result = pdf[
                    ["row_id", "split", "Label", "Attack"]
                ].copy()

                result["if_score"] = scores["if_score"]
                result["ae_score"] = scores["ae_score"]
                result["if_prediction"] = scores["if_prediction"]
                result["ae_prediction"] = scores["ae_prediction"]

                yield result

        schema = """
            row_id long,
            split string,
            Label int,
            Attack string,
            if_score double,
            ae_score double,
            if_prediction int,
            ae_prediction int
        """

        # Execute inference on Spark workers
        predictions = df.mapInPandas(
            score_partition,
            schema=schema
        )

        # Save predictions to HDFS
        predictions.write.mode(
            "errorifexists"
        ).parquet(args.output)

        print("[OK] Distributed scoring completed")
        print("[OK] Output:", args.output)

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
