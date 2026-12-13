import unittest

import numpy as np
import pandas as pd

from src.data_processing import create_features
from src.evaluation import evaluate_binary_classifier


def sample_row() -> dict[str, float]:
    return {
        "limit_balance": 100000,
        "education": 2,
        **{f"pay_status_{i}": 0 for i in range(1, 7)},
        **{f"bill_amount_{i}": i * 1000 for i in range(1, 7)},
        **{f"payment_amount_{i}": i * 100 for i in range(1, 7)},
    }


class BasicProjectTests(unittest.TestCase):
    def test_feature_engineering(self):
        features = create_features(pd.DataFrame([sample_row()]))
        self.assertEqual(len(features), 1)
        self.assertAlmostEqual(features.loc[0, "average_bill_6m"], 3500)
        self.assertEqual(features.loc[0, "months_delayed_6m"], 0)

    def test_evaluation(self):
        metrics = evaluate_binary_classifier(
            np.array([0, 0, 1, 1]),
            np.array([0.1, 0.7, 0.2, 0.9]),
            threshold=0.5,
        )
        self.assertEqual(metrics["true_positive"], 1)
        self.assertEqual(metrics["false_positive"], 1)


if __name__ == "__main__":
    unittest.main()

