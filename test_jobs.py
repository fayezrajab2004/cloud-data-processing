import gzip
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from benchmark import compare
from jobs import store_source, submit
from spark_manager import get_spark


class JobTests(unittest.TestCase):
    def test_speedup(self):
        runs = [{"size": 1, "times": {"task": [3, 4, 10]}},
                {"size": 4, "times": {"task": [2, 2, 4]}}]
        result = list(compare(runs))[1]
        self.assertEqual(result["Speedup"], 2)
        self.assertEqual(result["Efficiency (%)"], 50)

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
            result = json.loads(blobs[f"jobs/{folder.name}/results.json"])
            self.assertEqual(result["rows"], 2)
            self.assertIn(f"jobs/{folder.name}/operation.json", blobs)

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
