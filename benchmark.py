"""Measure the same two Spark actions on the same input for each configuration."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from analytics import correlation, hourly_trips
from data_loader import load_data
from spark_manager import get_spark


def benchmark(spark, path, repeats):
    data = load_data(spark, path)
    tasks = {
        "Correlation": lambda: correlation(data, "trip_distance", "fare_amount"),
        "Hourly trips": lambda: hourly_trips(data, "tpep_pickup_datetime").collect(),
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
    baseline = next(run for run in runs if run["size"] == 1)
    for run in sorted(runs, key=lambda r: r["size"]):
        for task, times in run["times"].items():
            elapsed = median(times)
            speedup = median(baseline["times"][task]) / elapsed
            yield {"Task": task, "Size": run["size"], "Median (s)": elapsed,
                   "Speedup": speedup, "Efficiency (%)": 100 * speedup / run["size"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", default="data/yellow_tripdata_2024-01.parquet")
    parser.add_argument("--workers", type=int, help="Actual fixed cluster size set externally")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1 or (args.workers is not None and args.workers < 1):
        parser.error("Specify positive sizes and repeats.")
    mode = "workers" if args.workers else "threads"
    folder = Path("outputs/benchmarks") / mode
    folder.mkdir(parents=True, exist_ok=True)
    for size in ([args.workers] if args.workers else [1, 2, 4, 8]):
        spark = get_spark(None if args.workers else f"local[{size}]")
        try:
            master = spark.sparkContext.master
            if args.workers and master.startswith("local"):
                raise ValueError("Set a cluster master through spark-submit first.")
            print(master, size, flush=True)
            run = {"size": size, "master": master, "data": Path(args.path).name,
                   "times": benchmark(spark, args.path, args.repeats)}
            (folder / f"{size}.json").write_text(json.dumps(run, indent=2))
        finally:
            spark.stop()
