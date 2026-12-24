# Spark Explorer

A cloud-based parallel data processing service built
using Python, PySpark, Streamlit and Microsoft Azure.

## Features

- Upload CSV, JSON and Parquet files.
- Preview and clean data.
- Calculate data statistics.
- Correlation and Hourly Aggregation.
- Linear Regression and K-Means.
- View job history and download results.
- Compare performance with different worker counts.

## Requirements

- Python 3.10
- Java 17

## Local Setup

```sh
python -m venv .venv
```

Activate the virtual environment on Linux:

```sh
source .venv/bin/activate
```

Or on Windows CMD:

```cmd
.venv\Scripts\activate
```

Install dependencies and run the application:

```sh
pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

Open http://127.0.0.1:8501.

The NYC taxi sample can be downloaded from
[NYC TLC](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
and saved as `data/yellow_tripdata_2024-01.parquet`.

## Azure Deployment

The application runs on an Azure virtual machine using
Spark Standalone and Azure Data Lake Storage Gen2.

Install Azure dependencies:

```sh
pip install -r requirements-azure.txt
```

Set the environment variables:

```sh
export AZURE_STORAGE_ACCOUNT='account_name'
export AZURE_STORAGE_CONTAINER='container_name'
export SPARK_MASTER='spark://127.0.0.1:7077'
export SPARK_USE_ABFSS=1
```

Configure the Hadoop Azure connector and managed identity
access before running Spark.

Input files and job results are stored in Azure Storage.
Nginx provides HTTPS access to the application.

The application does not require login.
Use public datasets and keep workspace URLs private.
Restrict access during testing and never commit credentials.

## Performance Tests

Run local benchmarks:

```sh
python benchmark.py
```

For cluster benchmarks:

```sh
spark-submit --master spark://127.0.0.1:7077 \
  --conf spark.dynamicAllocation.enabled=false \
  benchmark.py --experiment taxi-test --workers 1 \
  --path abfss://container@account.dfs.core.windows.net/inputs/file.parquet
```

Configure and test 1, 2, 4 and 8 workers separately.
Use the same dataset, Spark settings and experiment ID.

Each task runs once for warm-up and three times for measurement.

Results include execution time, speedup and efficiency.

We tested two dataset sizes: 50 MB and 342 MB.
All workers ran on one Azure VM with 4 vCPUs.

Results are saved in `outputs/benchmarks/`.