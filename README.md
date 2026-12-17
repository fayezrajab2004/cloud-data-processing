# Spark Explorer

Streamlit and PySpark workspace for CSV, JSON Lines, multiline JSON and Parquet.
Use Python 3.10 and Java 17. Keep the checkout in a path without spaces if Spark
has trouble starting on Windows.

## Local development

From the repository, create an isolated environment and start the app.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python -m streamlit run app.py --server.address 127.0.0.1
```

On Windows PowerShell use `.\.venv\Scripts\Activate.ps1` instead of the second
line. Run from an English path if Spark cannot resolve a Windows folder.
Open http://127.0.0.1:8501 and bookmark the **full URL** after the page loads.
Keep the workspace identifier private.

The local profile disables Spark SQL constraint propagation to avoid a Catalyst
Java heap error when planning linear regression on the full taxi dataset after cleaning.

The optional [NYC TLC sample](https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet)
belongs in `data/yellow_tripdata_2024-01.parquet`. The CLI demo in `main.py`
uses this file. The web app accepts other datasets.

1. Open Workspace, upload a file or choose the sample. CSV assumes headers and comma separators.
2. Choose Statistics and click Run job to save five measures. Preview shows up to 20 rows.
3. In Preparation, select columns for missing-value checks and choose whether to drop exact duplicates.
   The original stays unchanged. Repeat or retain those selections when running an analysis.
4. Choose two numeric columns for Pearson correlation, a timestamp for hourly counts,
   a numeric target and features for regression, or features and k for clustering.
   Model inputs exclude incomplete or nonfinite rows. Regression uses a seeded 80/20 split.
5. Open Job history for status, UTC times, settings, errors, JSON results and compressed CSV exports.
   Extract .gz files with gzip or 7-Zip. Treat text from untrusted files as data when importing into a spreadsheet.
6. Open Performance to compare timings. Local threads and cluster workers have separate results.

## Reopening a file

After a disconnect, return to the same URL including `?workspace=...`. Workspace
reopens the last saved input and JSON mode. Change file lets you select another
dataset. The saved reference changes when the new upload succeeds. Job history
keeps previous runs. A bare URL creates a separate workspace.

The app keeps the file name, storage reference and JSON setting in
`outputs/jobs/<workspace>/source.json` locally or `jobs/<workspace>/source.json`
in the private Azure container. The dataset is not uploaded again on refresh.
For older Azure workspaces without this record the app checks the latest saved
`operation.json` and its matching job status. An older upload with no saved job
cannot be matched to a workspace automatically. If the input has been removed
or the upload never finished, select the file again. A workspace link also
gives access to the input, so never publish it in screenshots or the demo URL.

This is a single-process teaching app. One job runs at a time. The queue does not
survive a process restart. A URL without `workspace` opens a new workspace. Anyone
with the full workspace URL can access that workspace, so keep it private and keep
the local demo on loopback. Inputs, job records and results stay in ignored
`outputs/jobs/<workspace>/`. Old shared local records remain on disk under
`outputs/jobs/local/` for the operator to recover privately.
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
Check recovery with a small test file before running the full dataset. Refresh
the same workspace, verify the preview, submit Statistics and check that the
input count under `inputs/` has not increased. Open the bare URL in a new
browser session and verify it has no previous file or jobs.
For a shared link put an authenticated HTTPS reverse proxy with WebSocket support
in front of Streamlit. The application itself does not provide login or tenant accounts.
Use a single app process and protect the driver disk. Configure retention for local
outputs and blobs. Treat workspace URLs as private access links within the restricted demo.

The Python SDK uses [DefaultAzureCredential](https://learn.microsoft.com/en-us/azure/storage/blobs/storage-blob-upload-python).
The input is uploaded under `inputs/` once per selection. In the single-VM profile,
each job stages the blob to a temporary file on that VM before Spark reads it.
Results go under `jobs/<workspace>/<job>/` as `operation.json`, `results.json` and,
when relevant, `rows.csv.gz`. Final `status.json` records are archived there too.
With the same workspace URL, Job history can list these records and serve downloads
from Blob Storage when the local copies are missing. Legacy blobs under `jobs/<job>/`
remain in the private container and require operator recovery because they have no
workspace association. Verify the blob prefixes and Spark UI on the VM with a small CSV.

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
Each local invocation gets a new experiment ID by default. If you pass `--experiment`,
choose an unused ID. Keep the input file, machine, Spark settings and available resources fixed.
For the original local run the Java active processor count was 8 and
`spark.sql.files.maxPartitionBytes` was 4194304. Each task uses raw data, one warm-up
and three timed actions. The measurements omit session startup, schema discovery,
UI rendering and export. Performance shows medians, speedup and efficiency.

For each actual cluster size, configure a fixed set of workers externally and verify
their number in Spark UI, then run from the same driver directory. Replace the master,
input path and worker count for the environment.

```sh
spark-submit --master spark://host:7077 --conf spark.dynamicAllocation.enabled=false \
  benchmark.py --experiment taxi-cluster-01 --workers 1 \
  --path abfss://container@account.dfs.core.windows.net/inputs/file.parquet
```

`--workers` labels the externally verified worker count. Repeat for 2, 4 and 8 or
document available equivalents. Use the same `--experiment` for the sizes in one
experiment and a fresh ID for each independent experiment. Keep cores and memory
per worker fixed. Results are saved under `outputs/benchmarks/<mode>/<experiment>/`.
Copy that experiment directory to the matching `threads` or `workers` directory on
the web server if the driver is separate.

Performance displays the most recently updated experiment for each mode. Speedup
and efficiency require a size-1 baseline and matching experiment ID, dataset ID,
tasks, repetition count and recorded Spark settings. The dataset ID uses the input
file paths, sizes and modification times. Use the same unchanged input across sizes.
Older JSON files without comparison metadata can still be viewed as raw timings
when no new experiment exists for that mode.
