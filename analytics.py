from pyspark.sql.functions import hour
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.clustering import KMeans

def correlation(data, column1, column2):
    return data.corr(column1, column2)


def hourly_trips(data, column):
    return data.groupBy(hour(column).alias("hour")).count().orderBy("hour")


def linear_regression(data, columns, target):
    assembler = VectorAssembler(
        inputCols=columns,
        outputCol="features"
    )

    new_data = assembler.transform(data)

    # Split data into training and testing
    train, test = new_data.randomSplit([0.8, 0.2], seed=42)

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

    print("RMSE:", rmse)

    return predictions



def kmeans(data, columns, k):
    assembler = VectorAssembler(
        inputCols=columns,
        outputCol="features"
    )

    new_data = assembler.transform(data)

    model = KMeans(k=k, seed=42).fit(new_data)

    result = model.transform(new_data)

    return result