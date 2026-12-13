import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from analytics import linear_regression
from data_loader import load_data
from measures import measures
from spark_manager import get_spark


class ProcessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark = get_spark()
        cls.addClassCleanup(cls.spark.stop)

    def test_session_reuse(self):
        self.assertIs(get_spark(), self.spark)

    def test_csv_and_json(self):
        with TemporaryDirectory() as folder:
            csv = Path(folder) / "trips.CSV"
            csv.write_text("fare\n10\n20\n", encoding="utf-8")
            lines = Path(folder) / "lines.json"
            lines.write_text('{"fare":10}\n{"fare":20}', encoding="utf-8")
            array = Path(folder) / "array.json"
            array.write_text('[\n{"fare":10},\n{"fare":20}\n]', encoding="utf-8")

            for path in (csv, lines, array):
                with self.subTest(file=path.name):
                    data = load_data(self.spark, path, multiline=path == array)
                    self.assertEqual(sorted(row.fare for row in data.collect()), [10, 20])

    def test_unsupported_format(self):
        with self.assertRaisesRegex(ValueError, "Unsupported file format"):
            load_data(self.spark, "trips.pdf")

    def test_measures_include_null_as_a_distinct_value(self):
        data = self.spark.sql("SELECT * FROM VALUES (1), (1), (NULL) AS t(`a.b`)")
        self.assertEqual(measures(data), {
            "rows": 3,
            "column_count": 1,
            "columns": [
                {"column": "a.b", "data_type": "int", "missing": 1, "distinct": 2}
            ],
        })

    def test_empty_dataset(self):
        summary = measures(self.spark.range(0))
        self.assertEqual(summary["rows"], 0)
        self.assertEqual(summary["columns"][0]["missing"], 0)
        self.assertEqual(summary["columns"][0]["distinct"], 0)

    def test_regression_returns_predictions_and_error(self):
        data = self.spark.range(100).selectExpr("id AS x", "2 * id + 3 AS y")
        result = linear_regression(data, ["x"], "y")
        self.assertIn("prediction", result.predictions.columns)
        self.assertAlmostEqual(result.rmse, 0.0, places=6)
