"""Single-process queue for the Streamlit application."""
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from uuid import uuid4

from data_loader import load_data
from processing import run_task


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def status_of(folder):
    job = json.loads((folder / "status.json").read_text(encoding="utf-8"))
    if job["status"] in ("Queued", "Running") and job.get("pid") != os.getpid():
        job.update(status="Failed", error="The application restarted. Submit this job again.")
    return job


def blob_container():
    from azure.identity import DefaultAzureCredential
    from azure.storage.blob import ContainerClient

    account = os.environ["AZURE_STORAGE_ACCOUNT"]
    return ContainerClient(
        f"https://{account}.blob.core.windows.net",
        os.environ["AZURE_STORAGE_CONTAINER"],
        credential=DefaultAzureCredential(),
    )


def upload(container, key, path):
    with path.open("rb") as file:
        container.upload_blob(key, file, overwrite=True)


def store_source(source, folder):
    folder.mkdir(parents=True, exist_ok=True)
    suffix = Path(source.name).suffix.lower()
    path = folder / f"{uuid4().hex}{suffix}"
    if isinstance(source, Path):
        path = source.resolve()
    else:
        path.write_bytes(source.getbuffer())
    if not os.getenv("AZURE_STORAGE_ACCOUNT"):
        return str(path)

    key = f"inputs/{uuid4().hex}{suffix}"
    try:
        upload(blob_container(), key, path)
    finally:
        if not isinstance(source, Path):
            path.unlink(missing_ok=True)
    return key


def read_source(spark, location, multiline, staging):
    account = os.getenv("AZURE_STORAGE_ACCOUNT")
    if not account:
        return load_data(spark, location, multiline=multiline)
    if os.getenv("SPARK_USE_ABFSS") == "1":
        container = os.environ["AZURE_STORAGE_CONTAINER"]
        path = f"abfss://{container}@{account}.dfs.core.windows.net/{location}"
    else:
        if not spark.sparkContext.master.startswith("local"):
            raise ValueError("Configure ABFSS for shared cluster input.")
        path = Path(staging) / Path(location).name
        with path.open("wb") as file:
            blob_container().download_blob(location).readinto(file)
    return load_data(spark, path, multiline=multiline)


def save(folder, job):
    temp = folder / "status.tmp"
    temp.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
    # Windows may briefly lock the old status file while the UI reads it.
    for attempt in range(10):
        try:
            temp.replace(folder / "status.json")
            return
        except PermissionError:
            if attempt == 9:
                raise
            sleep(0.05)


def submit(pool, spark, root, name, location, task, options):
    folder = root / uuid4().hex
    folder.mkdir(parents=True)
    job = dict(id=folder.name, pid=os.getpid(), dataset=name, task=task, options=options,
               status="Queued", submitted=now())
    save(folder, job)
    pool.submit(execute, spark, folder, location, job)
    return folder


def execute(spark, folder, location, job):
    started = perf_counter()
    job.update(status="Running", started=now())
    try:
        save(folder, job)
        with TemporaryDirectory() as staging:
            data = read_source(spark, location, job["options"]["multiline"], staging)
            result = run_task(data, job["task"], job["options"], folder)
        output = folder / "results.json"
        output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        if os.getenv("AZURE_STORAGE_ACCOUNT"):
            container = blob_container()
            prefix = f"jobs/{job['id']}"
            for path in (output, folder / "rows.csv.gz"):
                if path.exists():
                    upload(container, f"{prefix}/{path.name}", path)
            container.upload_blob(f"{prefix}/operation.json", json.dumps({
                "operation": job["task"], "options": job["options"], "input": location,
            }), overwrite=True)
        job.update(status="Completed")
    except Exception as exc:
        message = (str(exc) or type(exc).__name__).splitlines()[0][:350]
        if os.getenv("AZURE_STORAGE_ACCOUNT") and not isinstance(exc, ValueError):
            message = f"{type(exc).__name__}: check the input, storage permissions and Spark logs."
        job.update(status="Failed", error=message)
    finally:
        job.update(finished=now(), seconds=round(perf_counter() - started, 2))
        save(folder, job)
