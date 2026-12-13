from pathlib import PurePath


def load_data(spark, path, *, multiline=False):
    path = str(path)
    extension = PurePath(path).suffix.lower()

    if extension == ".csv":
        return spark.read.csv(path, header=True, inferSchema=True, mode="FAILFAST")

    if extension == ".json":
        return spark.read.option("inferTimestamp", True).json(
            path, multiLine=multiline, mode="FAILFAST"
        )

    if extension == ".parquet":
        return spark.read.parquet(path)

    raise ValueError("Unsupported file format. Use CSV, JSON or Parquet.")
