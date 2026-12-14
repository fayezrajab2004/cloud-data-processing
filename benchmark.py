"""Measure the same two Spark actions on the same input for each configuration."""
import argparse
import hashlib
import json
import re
from pathlib import Path
from statistics import median
from time import perf_counter
from uuid import uuid4

from analytics import correlation, hourly_trips
from data_loader import load_data
from spark_manager import get_spark


TASK_COLUMNS = {
    "Correlation": ["trip_distance", "fare_amount"],
    "Hourly trips": ["tpep_pickup_datetime"],
}


def dataset_id(spark, data):
    # Use the same filesystem metadata for local files and shared cluster input.
    context = spark.sparkContext
    hadoop = context._jsc.hadoopConfiguration()
    files = []
    for name in sorted(data.inputFiles()):
        path = context._jvm.org.apache.hadoop.fs.Path(name)
        status = path.getFileSystem(hadoop).getFileStatus(path)
        files.append((name, status.getLen(), status.getModificationTime()))
    if not files:
        raise ValueError("The benchmark input has no data files to identify.")
    return hashlib.sha256(json.dumps(files).encode("utf-8")).hexdigest()


def benchmark(data, repeats):
    tasks = {
        "Correlation": lambda: correlation(data, *TASK_COLUMNS["Correlation"]),
        "Hourly trips": lambda: hourly_trips(data, *TASK_COLUMNS["Hourly trips"]).collect(),
    }
    results = {}
    for name, action in tasks.items():
        action()  # Warm up the JVM and filesystem before timing.
        times = []
        for _ in range(repeats):
            start = perf_counter()
            action()
            times.append(perf_counter() - start)
        results[name] = times
        print(name, times, flush=True)
    return results


def compare(runs):
    fields = ("experiment_id", "dataset_id", "mode", "parameters")
    if any(not run.get(field) for run in runs for field in fields):
        raise ValueError("These results lack comparison metadata. Run the benchmark again for Speedup and Efficiency.")
    baseline = next((run for run in runs if run["size"] == 1), None)
    if baseline is None:
        raise ValueError("This experiment needs a size-1 baseline before results can be compared.")
    if len({run["size"] for run in runs}) != len(runs):
        raise ValueError("This experiment has duplicate sizes. Keep one result per size.")
    for run in runs:
        if any(run[field] != baseline[field] for field in fields):
            raise ValueError("Results must share the same experiment, dataset, execution mode and parameters.")
        if run["times"].keys() != baseline["parameters"]["tasks"].keys():
            raise ValueError("Results must contain the same benchmark tasks.")
        if any(len(times) != baseline["parameters"]["repeats"] for times in run["times"].values()):
            raise ValueError("Results must contain the recorded number of repetitions for each task.")

    baseline_times = {task: median(times) for task, times in baseline["times"].items()}
    for run in sorted(runs, key=lambda r: r["size"]):
        for task, times in run["times"].items():
            elapsed = median(times)
            speedup = baseline_times[task] / elapsed
            yield {"Task": task, "Size": run["size"], "Median (s)": elapsed,
                   "Speedup": speedup, "Efficiency (%)": 100 * speedup / run["size"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", default="data/yellow_tripdata_2024-01.parquet")
    parser.add_argument("--workers", type=int, help="Actual fixed cluster size set externally")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--experiment", help="Shared experiment ID, required with --workers")
    args = parser.parse_args()
    if args.repeats < 1 or (args.workers is not None and args.workers < 1):
        parser.error("Specify positive sizes and repeats.")
    if args.workers and not args.experiment:
        parser.error("Use --experiment to group measurements from the same cluster experiment.")
    if args.experiment is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.experiment):
        parser.error("Use letters, digits, hyphens or underscores for the experiment ID, starting with a letter or digit.")
    experiment_id = args.experiment or uuid4().hex
    mode = "workers" if args.workers else "threads"
    folder = Path("outputs/benchmarks") / mode / experiment_id
    try:
        folder.mkdir(parents=True, exist_ok=mode == "workers")
    except FileExistsError:
        parser.error("This experiment path already exists. Choose a new experiment ID.")
    print("Experiment", experiment_id, flush=True)
    for size in ([args.workers] if args.workers else [1, 2, 4, 8]):
        spark = get_spark(None if args.workers else f"local[{size}]")
        try:
            master = spark.sparkContext.master
            if args.workers and master.startswith("local"):
                raise ValueError("Set a cluster master through spark-submit first.")
            if not args.workers and master != f"local[{size}]":
                raise ValueError(f"Set the local Spark master to local[{size}].")
            print(master, size, flush=True)
            data = load_data(spark, args.path)
            conf = spark.sparkContext.getConf()
            parameters = {
                "tasks": TASK_COLUMNS,
                "repeats": args.repeats,
                "warmups": 1,
                "spark_version": spark.version,
                "cluster_master": master if args.workers else None,
                "spark_settings": {
                    "spark.sql.session.timeZone": spark.conf.get("spark.sql.session.timeZone"),
                    "spark.sql.files.maxPartitionBytes": spark.conf.get("spark.sql.files.maxPartitionBytes"),
                    "spark.sql.shuffle.partitions": spark.conf.get("spark.sql.shuffle.partitions"),
                    "spark.sql.adaptive.enabled": spark.conf.get("spark.sql.adaptive.enabled"),
                    "spark.dynamicAllocation.enabled": conf.get("spark.dynamicAllocation.enabled", "false"),
                    "spark.executor.cores": conf.get("spark.executor.cores"),
                    "spark.executor.memory": conf.get("spark.executor.memory"),
                },
            }
            run = {"experiment_id": experiment_id, "dataset_id": dataset_id(spark, data),
                   "mode": mode, "size": size, "master": master, "data": Path(args.path).name,
                   "parameters": parameters, "times": benchmark(data, args.repeats)}
            (folder / f"{size}.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
        finally:
            spark.stop()
