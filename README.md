# Spark Explorer

Streamlit and PySpark workspace for CSV, JSON Lines, multiline JSON and Parquet.
Use Python 3.10 and Java 17. Keep the checkout in a path without spaces if Spark
has trouble starting on Windows.

## Local development

Create a virtual environment, activate it and run these commands from the repository.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python -m streamlit run app.py --server.address 127.0.0.1
```

The optional [NYC TLC sample](https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet)
belongs in `data/yellow_tripdata_2024-01.parquet`. The CLI demo in `main.py`
uses this file. The web app accepts other datasets.

1. Open Workspace, upload a file or choose the sample. CSV assumes headers and comma separators.
2. Run Statistics to save five measures. The preview uses only 20 rows.
3. In Preparation, select columns for missing-value checks and choose whether to drop exact duplicates.
   The original stays unchanged. Repeat or retain those selections when running an analysis.
4. Choose two numeric columns for Pearson correlation, a timestamp for hourly counts,
   a numeric target and features for regression, or features and k for clustering.
   Model inputs exclude incomplete or nonfinite rows. Regression uses a seeded 80/20 split.
5. Open Job history for status, UTC times, settings, errors, JSON results and compressed CSV exports.
   Extract .gz files with gzip or 7-Zip. Treat text from untrusted files as data when importing into a spreadsheet.

This is a single-process teaching app. One job runs at a time. The queue does not
survive a process restart. The local profile shares history on this machine, so keep it
on loopback. Inputs, metadata and results remain in ignored `outputs/jobs/` until removed.
Streamlit keeps uploads and download buffers in memory. Its default upload limit is 200 MB.

## Azure handoff

Use a separate test deployment with an existing private Blob container and a VM identity
that can read and write blobs in that container. Install Java 17 and Python 3.10 with venv.
Do not commit credentials. Set variables on the VM before starting Streamlit.

```sh
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-azure.txt
export AZURE_STORAGE_ACCOUNT='replace_with_account_name'
export AZURE_STORAGE_CONTAINER='replace_with_container_name'
export SPARK_MASTER='local[2]'
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

For a private test, forward port 8501 over the team's existing SSH connection.
For a shared link put an authenticated HTTPS reverse proxy with WebSocket support
in front of Streamlit. The application itself does not provide login or tenant accounts.
Use a single app process and protect the driver disk. Configure retention for local
outputs and blobs. Azure mode scopes the history view to the current Streamlit session.

The Python SDK uses [DefaultAzureCredential](https://learn.microsoft.com/en-us/azure/storage/blobs/storage-blob-upload-python).
The input is uploaded under `inputs/` once per selection. In the single-VM profile,
each job stages the blob to a temporary file on that VM before Spark reads it.
Results go under `jobs/<id>/` as `operation.json`, `results.json` and, when relevant,
`rows.csv.gz`. Local copies support downloads. Verify both blob prefixes and the Spark UI
on the VM with a small CSV before testing the full sample.

For distributed execution set `SPARK_MASTER` to the actual cluster master, e.g.
`spark://host:7077`, and `SPARK_USE_ABFSS=1`. This requires an ADLS Gen2 account
with the same container, a matching Hadoop Azure connector and authenticated
[ABFS access](https://hadoop.apache.org/docs/stable/hadoop-azure/abfs.html) on driver
and executors. The Python SDK credentials alone do not configure Hadoop.
Run the driver where all workers can reach it. Do not reuse the Windows
loopback environment script on a cluster. Confirm the active executors and input
path with a real Spark job. Local threads on a VM are not independent worker nodes.

## Performance

Run `python benchmark.py` with the sample to measure local thread counts 1, 2, 4 and 8.
Keep the input file, machine, Spark settings and available resources fixed.
For the original local run the Java active processor count was 8 and
`spark.sql.files.maxPartitionBytes` was 4194304. Each task uses raw data, one warm-up
and three timed actions. The measurements omit session startup, schema discovery,
UI rendering and export. Performance shows medians, speedup and efficiency.

For each actual cluster size, configure a fixed set of workers externally and verify
their number in Spark UI, then run from the same driver directory. Replace the master,
input path and worker count for the environment.

```sh
spark-submit --master spark://host:7077 --conf spark.dynamicAllocation.enabled=false \
  benchmark.py --workers 1 --path abfss://container@account.dfs.core.windows.net/inputs/file.parquet
```

`--workers` labels the measured size. It does not provision or count machines.
Repeat for 2, 4 and 8 workers or document available equivalents. Keep cores and memory
per worker fixed. Start a separate results directory for each experiment by archiving
`outputs/benchmarks/workers/` beforehand. Copy the JSON files to that directory on
the web server if the driver is separate. Never mix local thread and cluster results.
