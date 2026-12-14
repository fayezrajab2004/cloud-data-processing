import os

from pyspark.sql import SparkSession


def get_spark(master="local[2]"):
    builder = SparkSession.builder.appName("Cloud Project")
    if master:
        builder = builder.master(master)
        if (master == "local" or master.startswith("local[")) and not os.getenv("AZURE_STORAGE_ACCOUNT"):
            builder = builder.config("spark.sql.constraintPropagation.enabled", "false")
    return builder.getOrCreate()
