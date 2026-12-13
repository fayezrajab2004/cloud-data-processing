from dataclasses import dataclass

from pyspark.sql import DataFrame
from pyspark.sql.functions import hour
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.clustering import KMeans


@dataclass
class RegressionResult:
    predictions: DataFrame
    rmse: float


def correlation(data, column1, column2):
    return data.corr(column1, column2)


def hourly_trips(data, column):
    return data.groupBy(hour(column).alias("hour")).count().orderBy("hour")


def linear_regression(data, columns, target) -> RegressionResult:
    assembler = VectorAssembler(
        inputCols=columns,
        outputCol="features"
    )

    new_data = assembler.transform(data)

    # Split data into training and testing
    train, test = new_data.randomSplit([0.8, 0.2], seed=42)

    if train.isEmpty() or test.isEmpty():
        raise ValueError("Not enough rows for a train/test split. Try a larger dataset.")

    # Train the model
    model = LinearRegression(
        featuresCol="features",
        labelCol=target
    ).fit(train)

    # Predict results
    predictions = model.transform(test)

    # Evaluate the model
    evaluator = RegressionEvaluator(
        labelCol=target,
        predictionCol="prediction",
        metricName="rmse"
    )

    rmse = evaluator.evaluate(predictions)

    return RegressionResult(predictions=predictions, rmse=rmse)


def kmeans(data, columns, k, scale=False):
    assembler = VectorAssembler(
        inputCols=columns,
        outputCol="features"
    )

    new_data = assembler.transform(data)

    if scale:
        scaler = StandardScaler(inputCol="features", outputCol="scaled")
        new_data = scaler.fit(new_data).transform(new_data)
    feature_col = "scaled" if scale else "features"
    model = KMeans(k=k, seed=42, featuresCol=feature_col).fit(new_data)

    result = model.transform(new_data)

    return result
