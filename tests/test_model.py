import unittest

import pandas as pd

from train import FEATURES, prepare_data, train_model


def make_sample_data(rows=80):
    records = []
    for index in range(rows):
        at_risk = index % 2
        records.append({
            "age": 16 + index % 5,
            "studytime": 1 + index % 4,
            "failures": at_risk,
            "absences": (index * 3) % 20,
            "Medu": index % 5,
            "Fedu": (index + 1) % 5,
            "higher": "yes" if index % 3 else "no",
            "internet": "yes" if index % 4 else "no",
            "address": "U" if index % 2 else "R",
            "G3": 7 if at_risk else 13,
        })
    return pd.DataFrame(records)


class StudentRiskModelTests(unittest.TestCase):
    def test_prepare_data_uses_expected_features(self):
        X, y = prepare_data(make_sample_data())
        self.assertEqual(list(X.columns), FEATURES)
        self.assertNotIn("G3", X.columns)
        self.assertEqual(set(y.unique()), {0, 1})

    def test_prepare_data_reports_missing_columns(self):
        with self.assertRaisesRegex(ValueError, "age"):
            prepare_data(make_sample_data().drop(columns=["age"]))

    def test_training_returns_pipeline_and_metrics(self):
        model, metrics = train_model(make_sample_data())
        self.assertEqual(list(model.named_steps), ["scaler", "classifier"])
        self.assertEqual(metrics["total_rows"], 80)
        self.assertEqual(metrics["test_rows"], 16)
        self.assertFalse(metrics["probabilities_calibrated"])
        self.assertEqual(model.predict_proba(pd.DataFrame([{
            "age": 17, "studytime": 2, "failures": 0, "absences": 2,
            "Medu": 2, "Fedu": 2, "higher": 1, "internet": 1, "address": 1,
        }])).shape, (1, 2))


if __name__ == "__main__":
    unittest.main()
