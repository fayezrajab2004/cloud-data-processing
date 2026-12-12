from pyspark.sql import SparkSession
from measures import measures
from preparation import remove_missing, remove_duplicates
from analytics import correlation, hourly_trips, linear_regression, kmeans


# Create Spark session
spark = SparkSession.builder.appName("Cloud Project").master("local[2]").getOrCreate()


# Read dataset
data = spark.read.parquet("data/yellow_tripdata_2024-01.parquet")


# Calculate data measures
measures(data)


# Remove missing values
clean_data = remove_missing(data)
print("Rows Before:", data.count())
print("Rows After:", clean_data.count())


# Remove duplicate rows
new_data = remove_duplicates(clean_data)
print("Rows After Removing Duplicates:", new_data.count())


# Calculate correlation
result = correlation(new_data, "trip_distance", "fare_amount")
print("Correlation:", result)


# Count trips by hour
result = hourly_trips(new_data, "tpep_pickup_datetime")
result.show(24)


# Prepare features for linear regression
result = linear_regression(
    new_data,
    ["trip_distance", "passenger_count"],
    "fare_amount"
)

result.select("features", "fare_amount", "prediction").show(5)


# K-Means clustering
result = kmeans(
    new_data,
    ["trip_distance", "fare_amount"],
    3
)

result.select("trip_distance", "fare_amount", "prediction").show(10)

result.groupBy("prediction").count().show()


# Stop Spark session
spark.stop()