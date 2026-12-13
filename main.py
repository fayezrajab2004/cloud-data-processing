from analytics import correlation, hourly_trips, kmeans, linear_regression
from data_loader import load_data
from measures import measures
from preparation import remove_duplicates, remove_missing
from spark_manager import get_spark


def print_measures(summary):
    columns = summary["columns"]
    print("Rows:", summary["rows"])
    print("Columns:", summary["column_count"])
    print("Data Types:", [(c["column"], c["data_type"]) for c in columns])
    print("Missing Values:")
    for column in columns:
        print(column["column"], ":", column["missing"])
    print("Distinct Values:")
    for column in columns:
        print(column["column"], ":", column["distinct"])


def run_taxi_example(data):
    summary = measures(data)
    print_measures(summary)

    clean_data = remove_missing(data)
    print("Rows Before:", summary["rows"])
    print("Rows After:", clean_data.count())
    prepared = remove_duplicates(clean_data)
    print("Rows After Removing Duplicates:", prepared.count())

    print("Correlation:", correlation(prepared, "trip_distance", "fare_amount"))
    hourly_trips(prepared, "tpep_pickup_datetime").show(24)

    regression = linear_regression(
        prepared, ["trip_distance", "passenger_count"], "fare_amount"
    )
    print("RMSE:", regression.rmse)
    regression.predictions.select("features", "fare_amount", "prediction").show(5)

    clusters = kmeans(prepared, ["trip_distance", "fare_amount"], 3)
    clusters.select("trip_distance", "fare_amount", "prediction").show(10)
    clusters.groupBy("prediction").count().show()


def main():
    spark = get_spark()
    try:
        data = load_data(spark, "data/yellow_tripdata_2024-01.parquet")
        run_taxi_example(data)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
