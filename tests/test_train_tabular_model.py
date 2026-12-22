import unittest

import pandas as pd

from src.train_tabular_model import prepare_data


class PrepareTabularDataTests(unittest.TestCase):
    def test_removes_duplicates_and_excludes_metadata_leaking_target(self):
        frame = pd.DataFrame(
            [
                {
                    "x": -0.1,
                    "y": -0.1,
                    "region": None,
                    "country": None,
                    "reportingDate": None,
                    "cld": 12.0,
                    "dominant_land_cover": 3,
                    "lumpy": 0,
                },
                {
                    "x": -0.1,
                    "y": -0.1,
                    "region": None,
                    "country": None,
                    "reportingDate": None,
                    "cld": 12.0,
                    "dominant_land_cover": 3,
                    "lumpy": 0,
                },
                {
                    "x": 0.3,
                    "y": 0.3,
                    "region": "Example",
                    "country": "Example",
                    "reportingDate": "2024-01-01",
                    "cld": 18.0,
                    "dominant_land_cover": 5,
                    "lumpy": 1,
                },
            ]
        )

        features, target, groups, feature_columns, duplicates_removed = prepare_data(frame)

        self.assertEqual(duplicates_removed, 1)
        self.assertEqual(feature_columns, ["x", "y", "cld", "dominant_land_cover"])
        self.assertEqual(len(features), 2)
        self.assertEqual(target.tolist(), [0, 1])
        self.assertNotEqual(groups[0], groups[1])

    def test_rejects_missing_feature_values(self):
        frame = pd.DataFrame(
            [
                {
                    "x": 0.0, "y": 0.0, "region": None, "country": None,
                    "reportingDate": None, "cld": None, "dominant_land_cover": 1,
                    "lumpy": 0,
                },
                {
                    "x": 1.0, "y": 1.0, "region": "Example", "country": "Example",
                    "reportingDate": "2024-01-01", "cld": 2.0,
                    "dominant_land_cover": 2, "lumpy": 1,
                },
            ]
        )

        with self.assertRaisesRegex(ValueError, "Predictor columns contain missing values"):
            prepare_data(frame)


if __name__ == "__main__":
    unittest.main()
