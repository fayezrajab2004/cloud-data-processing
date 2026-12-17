import gzip
import json
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from benchmark import compare
from jobs import store_source, submit
from spark_manager import get_spark


BENCHMARK_METADATA = {
    "experiment_id": "experiment-a",
    "data": "trips.parquet",
    "dataset_id": "dataset-a",
    "mode": "threads",
    "parameters": {"tasks": {"task": ["column"]}, "repeats": 3},
}


class JobTests(unittest.TestCase):
    def test_speedup(self):
        runs = [dict(BENCHMARK_METADATA, size=1, times={"task": [3, 4, 10]}),
                dict(BENCHMARK_METADATA, size=4, times={"task": [2, 2, 4]})]
        result = list(compare(runs))[1]
        self.assertEqual(result["Speedup"], 2)
        self.assertEqual(result["Efficiency (%)"], 50)

    def test_comparison_rejects_mismatched_results(self):
        baseline = dict(BENCHMARK_METADATA, size=1, times={"task": [3, 4, 10]})
        measurement = dict(BENCHMARK_METADATA, size=4, times={"task": [2, 2, 4]})
        mismatches = {
            "experiment": ({"experiment_id": "experiment-b"}, "same experiment"),
            "dataset": ({"dataset_id": "dataset-b"}, "same experiment"),
            "mode": ({"mode": "workers"}, "same experiment"),
            "parameters": ({"parameters": {"tasks": {"task": ["different"]}, "repeats": 3}}, "parameters"),
            "task": ({"times": {"other task": [2, 2, 4]}}, "same benchmark tasks"),
            "repetitions": ({"times": {"task": [2, 4]}}, "number of repetitions"),
        }
        for name, (changes, message) in mismatches.items():
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, message):
                next(compare([baseline, {**measurement, **changes}]))
        with self.assertRaisesRegex(ValueError, "lack comparison metadata"):
            next(compare([baseline, {"size": 4, "times": measurement["times"]}]))

    def test_executor_submission_failure_is_saved(self):
        pool = ThreadPoolExecutor(max_workers=1)
        pool.shutdown()
        with TemporaryDirectory() as tmp:
            folder = submit(pool, None, Path(tmp), "sample.csv", "sample.csv",
                            "Statistics", {"multiline": False})
            job = json.loads((folder / "status.json").read_text(encoding="utf-8"))
            self.assertEqual(job["status"], "Failed")
            self.assertIn("Could not submit the job to the executor", job["error"])
            self.assertTrue(job["finished"])
            self.assertNotIn("started", job)

    @patch("jobs.read_source")
    @patch("jobs.run_task")
    @patch("jobs.blob_container")
    def test_history_persists_and_is_scoped_to_workspace(self, storage, run_task, _read_source):
        app_path = Path(__file__).resolve().with_name("app.py")
        original_dir = Path.cwd()
        blobs = {}
        container = storage.return_value
        container.upload_blob.side_effect = lambda key, data, **kwargs: blobs.update({
            key: data if isinstance(data, str) else data.read()
        })
        container.list_blobs.side_effect = lambda name_starts_with: [
            SimpleNamespace(name=key) for key in blobs if key.startswith(name_starts_with)
        ]
        container.download_blob.side_effect = lambda key: SimpleNamespace(readall=lambda: blobs[key])

        def prepare(data, task, options, folder):
            (folder / "rows.csv.gz").write_bytes(gzip.compress(b"fare\n4\n"))
            return {"Before": 2, "After": 1, "Removed": 1, "preview": [{"fare": 4}]}

        run_task.side_effect = prepare
        for account in ("", "mock-azure"):
            with self.subTest(account=account), patch.dict(os.environ, AZURE_STORAGE_ACCOUNT=account):
                with TemporaryDirectory() as tmp:
                    try:
                        os.chdir(tmp)
                        first = AppTest.from_file(app_path, default_timeout=30).run()
                        workspace = first.query_params["workspace"]
                        root = Path("outputs/jobs") / workspace
                        with ThreadPoolExecutor(max_workers=1) as pool:
                            folder = submit(pool, None, root, "private.csv", "input", "Preparation",
                                            {"multiline": False})
                        if account:
                            prefix = f"jobs/{workspace}/{folder.name}"
                            new_driver = Path(tmp) / "new-driver"
                            new_driver.mkdir()
                            os.chdir(new_driver)

                        reopened = AppTest.from_file(app_path, default_timeout=30)
                        reopened.query_params["workspace"] = workspace
                        reopened.run().radio[0].set_value("Job history").run()
                        self.assertFalse(reopened.exception)
                        self.assertEqual(list(reopened.dataframe[0].value["Dataset"]), ["private.csv"])
                        self.assertEqual([button.proto.label for button in reopened.get("download_button")],
                                         ["Download results", "Download all output rows"])
                        if account:
                            container.list_blobs.assert_any_call(name_starts_with=f"jobs/{workspace}/")
                            container.download_blob.assert_any_call(f"{prefix}/status.json")
                            container.download_blob.assert_any_call(f"{prefix}/results.json")
                            container.download_blob.assert_any_call(f"{prefix}/rows.csv.gz")

                        other = AppTest.from_file(app_path, default_timeout=30)
                        other.query_params["workspace"] = "../local"
                        other.run().radio[0].set_value("Job history").run()
                        self.assertNotEqual(other.query_params["workspace"], workspace)
                        self.assertFalse(other.dataframe)
                        self.assertFalse(other.get("download_button"))
                    finally:
                        os.chdir(original_dir)

    @patch.dict("os.environ", {"AZURE_STORAGE_ACCOUNT": "example", "SPARK_USE_ABFSS": "0"})
    @patch("jobs.blob_container")
    def test_blob_round_trip_with_mock_storage(self, storage):
        blobs = {}

        def put(key, content, **kwargs):
            blobs[key] = content if isinstance(content, str) else content.read()

        container = storage.return_value
        container.upload_blob.side_effect = put
        spark = get_spark()
        self.addCleanup(spark.stop)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "sample.csv"
            source.write_text("x,y\n1,2\n3,4")
            key = store_source(source, root)
            container.download_blob.return_value.readinto.side_effect = lambda f: f.write(blobs[key])
            with ThreadPoolExecutor(max_workers=1) as pool:
                folder = submit(pool, spark, root, source.name, key, "Statistics", {"multiline": False})
            container.download_blob.assert_called_once_with(key)
            prefix = f"jobs/{root.name}/{folder.name}"
            result = json.loads(blobs[f"{prefix}/results.json"])
            self.assertEqual(result["rows"], 2)
            self.assertIn(f"{prefix}/operation.json", blobs)
            self.assertEqual(json.loads(blobs[f"{prefix}/status.json"])["status"], "Completed")

    @patch.dict("os.environ", {"AZURE_STORAGE_ACCOUNT": ""})
    def test_pipeline(self):
        spark = get_spark()
        self.addCleanup(spark.stop)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "trips.csv"
            lines = [f"{i},{2*i+3},2024-01-01T12:30:00" for i in range(100)]
            path.write_text("x,y,time\n" + "\n".join(lines + [lines[0], ",2,"]))
            options = dict(multiline=False, missing=["x"], duplicates=True,
                           columns=["x", "y"], k=2, scale=True)
            cases = {
                "Statistics": {}, "Preparation": {}, "Correlation": {},
                "Hourly trips": {"columns": ["time"]}, "Linear regression": {},
                "K-Means": {}, "Bad task": {},
            }
            with ThreadPoolExecutor(max_workers=1) as pool:
                folders = {task: submit(pool, spark, root, path.name, path, task,
                                        {**options, **extra}) for task, extra in cases.items()}
            results = {}
            for task, folder in folders.items():
                job = json.loads((folder / "status.json").read_text())
                if task == "Bad task":
                    self.assertEqual(job["status"], "Failed")
                    continue
                self.assertEqual(job["status"], "Completed", job)
                results[task] = json.loads((folder / "results.json").read_text())
            self.assertEqual(results["Statistics"]["rows"], 102)
            self.assertEqual(results["Preparation"]["After"], 100)
            self.assertEqual(results["Hourly trips"]["hours"][0]["count"], 100)
            self.assertAlmostEqual(results["Correlation"]["Pearson r"], 1)
            self.assertAlmostEqual(results["Linear regression"]["RMSE"], 0, places=5)
            self.assertEqual(len(results["K-Means"]["clusters"]), 2)
            with gzip.open(folders["Preparation"] / "rows.csv.gz", "rt") as file:
                self.assertEqual(len(file.readlines()), 101)
