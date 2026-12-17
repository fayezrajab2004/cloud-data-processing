"""Single-process queue for the Streamlit application."""
import json
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from uuid import uuid4

from data_loader import load_data
from processing import run_task


logger = logging.getLogger(__name__)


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


def job_prefix(folder):
    return f"jobs/{folder.parent.name}/{folder.name}"


def archived_jobs(root):
    if not os.getenv("AZURE_STORAGE_ACCOUNT"):
        return
    container = blob_container()
    prefix = f"jobs/{root.name}/"
    for blob in container.list_blobs(name_starts_with=prefix):
        if not blob.name.startswith(prefix):
            continue
        relative = blob.name[len(prefix):]
        if not re.fullmatch(r"[0-9a-f]{32}/status\.json", relative):
            continue
        job_id = relative.split("/")[0]
        if (root / job_id / "status.json").is_file():
            continue
        job = json.loads(container.download_blob(blob.name).readall())
        if job["id"] == job_id and job["status"] in ("Completed", "Failed"):
            yield job


def read_result(folder, name):
    path = folder / name
    if path.is_file() or not os.getenv("AZURE_STORAGE_ACCOUNT"):
        return path.read_bytes()
    return blob_container().download_blob(f"{job_prefix(folder)}/{name}").readall()


def remember_input(root, source):
    """Save a reference, never a second copy of the dataset."""
    record = json.dumps(source)
    if os.getenv("AZURE_STORAGE_ACCOUNT"):
        blob_container().upload_blob(f"jobs/{root.name}/source.json", record, overwrite=True)
    else:
        root.mkdir(parents=True, exist_ok=True)
        (root / "source.json").write_text(record, encoding="utf-8")


def restore_input(root):
    if not os.getenv("AZURE_STORAGE_ACCOUNT"):
        path = root / "source.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    container = blob_container()
    key = f"jobs/{root.name}/source.json"
    if container.get_blob_client(key).exists():
        source = json.loads(container.download_blob(key).readall())
    else:
        # Older releases saved the input reference only after a successful job.
        prefix = f"jobs/{root.name}/"
        records = [b for b in container.list_blobs(name_starts_with=prefix)
                   if re.fullmatch(prefix + r"[0-9a-f]{32}/operation\.json", b.name)]
        if not records:
            return None
        latest = max(records, key=lambda b: b.last_modified)
        operation = json.loads(container.download_blob(latest.name).readall())
        status = json.loads(container.download_blob(latest.name.replace("operation.json", "status.json")).readall())
        source = {"name": status["dataset"], "location": operation["input"],
                  "multiline": operation["options"].get("multiline", False)}

    if not re.fullmatch(r"inputs/[0-9a-f]{32}\.(csv|json|parquet)", source["location"]):
        raise ValueError("Invalid stored file reference.")
    return source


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
    try:
        temp.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
        # Windows may briefly lock the old status file while the UI reads it.
        for attempt in range(10):
            try:
                temp.replace(folder / "status.json")
                break
            except PermissionError:
                if attempt == 9:
                    raise
                sleep(0.05)
    except Exception:
        logger.exception("Could not save %s status for job %s", job["status"], folder.name)
        raise
    if os.getenv("AZURE_STORAGE_ACCOUNT") and job["status"] in ("Completed", "Failed"):
        try:
            upload(blob_container(), f"{job_prefix(folder)}/status.json", folder / "status.json")
        except Exception:
            logger.exception("Could not archive status for job %s", folder.name)


def submit(pool, spark, root, name, location, task, options):
    folder = root / uuid4().hex
    folder.mkdir(parents=True)
    job = dict(id=folder.name, pid=os.getpid(), dataset=name, task=task, options=options,
               status="Queued", submitted=now())
    save(folder, job)
    try:
        pool.submit(execute, spark, folder, location, job)
    except Exception:
        job.update(status="Failed", finished=now(),
                   error="Could not submit the job to the executor. Try submitting it again.")
        save(folder, job)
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
        rows = folder / "rows.csv.gz"
        if os.getenv("AZURE_STORAGE_ACCOUNT"):
            container = blob_container()
            prefix = job_prefix(folder)
            for path in (output, rows):
                if path.exists():
                    upload(container, f"{prefix}/{path.name}", path)
            container.upload_blob(f"{prefix}/operation.json", json.dumps({
                "operation": job["task"], "options": job["options"], "input": location,
            }), overwrite=True)
        job.update(status="Completed", has_rows=rows.is_file())
    except Exception as exc:
        message = (str(exc) or type(exc).__name__).splitlines()[0][:350]
        if os.getenv("AZURE_STORAGE_ACCOUNT") and not isinstance(exc, ValueError):
            message = f"{type(exc).__name__}: check the input, storage permissions and Spark logs."
        job.update(status="Failed", error=message)
    finally:
        job.update(finished=now(), seconds=round(perf_counter() - started, 2))
        save(folder, job)
