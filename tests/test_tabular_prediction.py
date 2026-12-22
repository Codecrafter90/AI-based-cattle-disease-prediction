import unittest

import numpy as np
import pandas as pd

from src.tabular_prediction import prepare_prediction_features, score_tabular_frame


class FakeModel:
    def predict_proba(self, features):
        self.features = features
        return np.array([[0.8, 0.2], [0.1, 0.9]])


class TabularPredictionTests(unittest.TestCase):
    def setUp(self):
        self.metadata = {
            "feature_columns": ["x", "dominant_land_cover"],
            "categorical_columns": ["dominant_land_cover"],
            "decision_threshold": 0.5,
        }
        self.frame = pd.DataFrame(
            {
                "x": [1.0, 2.0],
                "dominant_land_cover": [3, 5],
                "lumpy": [0, 1],
                "country": ["A", "B"],
            }
        )

    def test_selects_only_features_and_converts_categories_for_model(self):
        features = prepare_prediction_features(self.frame, self.metadata)

        self.assertEqual(list(features.columns), ["x", "dominant_land_cover"])
        self.assertEqual(features["dominant_land_cover"].tolist(), ["3", "5"])
        self.assertNotIn("lumpy", features.columns)
        self.assertNotIn("country", features.columns)

    def test_scores_rows_without_overwriting_input_labels(self):
        model = FakeModel()

        result = score_tabular_frame(self.frame, model, self.metadata)

        self.assertEqual(result["lumpy"].tolist(), [0, 1])
        self.assertEqual(
            result["model_predicted_lumpy_label"].tolist(),
            ["No lumpy label", "Lumpy label"],
        )
        self.assertEqual(result["model_lumpy_score"].tolist(), [0.2, 0.9])
        self.assertNotIn("lumpy", model.features.columns)

    def test_rejects_missing_required_features(self):
        with self.assertRaisesRegex(ValueError, "missing required model columns"):
            prepare_prediction_features(
                self.frame.drop(columns=["x"]), self.metadata
            )

    def test_rejects_missing_feature_values(self):
        frame = self.frame.copy()
        frame.loc[0, "x"] = np.nan

        with self.assertRaisesRegex(ValueError, "contain missing values"):
            prepare_prediction_features(frame, self.metadata)


if __name__ == "__main__":
    unittest.main()
