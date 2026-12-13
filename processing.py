"""Spark operations shared by the UI and background jobs."""
import csv
import gzip
import json
import math

from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.sql import functions as F

from analytics import correlation, hourly_trips, kmeans, linear_regression
from measures import measures
from preparation import prepare


def export_rows(data, folder):
    # Stream partitions instead of collecting the whole output in pandas.
    with gzip.open(folder / "rows.csv.gz", "wt", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(data.columns)
        writer.writerows(data.toLocalIterator())


def preview(data):
    return [json.loads(row) for row in data.limit(20).toJSON().collect()]


def run_task(data, task, options, folder):
    if task == "Statistics":
        return measures(data)

    # Use safe internal column names, including for headers like "fare.usd".
    names = dict(zip(data.columns, [f"c{i}" for i in range(len(data.columns))]))
    frame = data.toDF(*names.values())
    missing = [names[c] for c in options.get("missing", [])]
    prepared = prepare(frame, missing, options.get("duplicates", False))
    if task == "Preparation":
        result = prepared.toDF(*names).persist()
        try:
            before, after = data.count(), result.count()
            export_rows(result, folder)
            return {"Before": before, "After": after, "Removed": before - after,
                    "preview": preview(result)}
        finally:
            result.unpersist()

    chosen = options["columns"]
    cols = [names[c] for c in chosen]
    if task == "Hourly trips":
        grouped = hourly_trips(prepared.dropna(subset=cols), cols[0])
        hours = [r.asDict() for r in grouped.collect()]
        if not hours:
            raise ValueError("No valid timestamps in the selected column.")
        return {"hours": hours}

    # Model inputs must be finite. Keep a count of excluded rows.
    inputs = prepared.select(*[F.col(c).cast("double").alias(c) for c in cols])
    valid = inputs.dropna()
    for col in cols:
        valid = valid.filter(F.abs(F.col(col)) < float("inf"))
    valid.persist()
    try:
        total = valid.count()
        if total < 2:
            raise ValueError("Select columns with at least two complete numeric rows.")
        metrics = {"Rows used": total, "Excluded": data.count() - total}
        if task == "Correlation":
            value = correlation(valid, *cols)
            if not math.isfinite(value):
                raise ValueError("Correlation needs two columns with varying values.")
            return {**metrics, "Pearson r": value}

        prediction = "prediction"
        while prediction in chosen:
            prediction = "_" + prediction
        if task == "Linear regression":
            fit = linear_regression(valid, cols[:-1], cols[-1])
            if not math.isfinite(fit.rmse):
                raise ValueError("Unable to calculate RMSE. Check your target values.")
            metrics["RMSE"] = fit.rmse
            output = fit.predictions
        elif task == "K-Means":
            k = options["k"]
            if valid.distinct().limit(k).count() < k:
                raise ValueError("Choose fewer clusters or more distinct input rows.")
            output = kmeans(valid, cols, k, options["scale"])
            features = "scaled" if options["scale"] else "features"
            groups = output.groupBy("prediction").count().orderBy("prediction")
            metrics["clusters"] = [r.asDict() for r in groups.collect()]
            if len(metrics["clusters"]) > 1:
                score = ClusteringEvaluator(featuresCol=features).evaluate(output)
                if math.isfinite(score):
                    metrics["Silhouette"] = score
        else:
            raise ValueError("Unknown operation")
        rows = output.select(*cols, "prediction").toDF(*chosen, prediction)
        export_rows(rows, folder)
        return {**metrics, "preview": preview(rows)}
    finally:
        valid.unpersist()
