import unittest

import pandas as pd

from src.config import FORECAST_HORIZON
from src.selection import chronological_train_validation_test_split


class ChronologicalSplitTests(unittest.TestCase):
    def test_return_targets_end_before_each_holdout(self):
        sessions = pd.bdate_range("2025-01-02", periods=100)
        split = chronological_train_validation_test_split(sessions)

        for earlier, later in (
            (split.train_index, split.validation_index),
            (split.validation_index, split.test_index),
        ):
            with self.subTest(holdout_start=later[0]):
                last_target_end = sessions.get_loc(earlier[-1]) + FORECAST_HORIZON
                self.assertLess(last_target_end, sessions.get_loc(later[0]))
