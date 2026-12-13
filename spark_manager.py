from pyspark.sql import SparkSession


def get_spark(master="local[2]"):
    builder = SparkSession.builder.appName("Cloud Project")
    if master:
        builder = builder.master(master)
    return builder.getOrCreate()
