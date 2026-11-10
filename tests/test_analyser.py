"""
COMP09118_CW_CAMPUSxx_LastName_BannerID
Unit, integration and ML tests (Python standard library unittest).

Run:  python -m unittest -v
Test IDs (TC-xx) match the test plan in the README / report appendix.
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from analyser import cleaning, config, evaluation, models, storage
from analyser.predictor import RiskPredictor, save_model


def raw_sample(n=5) -> pd.DataFrame:
    """A few real rows from the raw file, as they come from the CSV."""
    return cleaning.load_raw().head(n).copy()


class TestCleaning(unittest.TestCase):
    def test_tc01_raw_file_loads_with_expected_shape(self):
        df = cleaning.load_raw()
        self.assertEqual(df.shape, (649, 33))

    def test_tc02_missing_column_is_rejected(self):
        with self.assertRaises(ValueError):
            cleaning.clean(raw_sample().drop(columns=["absences"]))

    def test_tc03_duplicates_removed(self):
        df = pd.concat([raw_sample(3), raw_sample(1)])
        out, report = cleaning.clean(df)
        self.assertEqual(len(out), 3)
        self.assertEqual(report["duplicates_removed"], 1)

    def test_tc04_out_of_range_number_becomes_missing(self):
        df = raw_sample()
        df["absences"] = df["absences"].astype(object)   # allow a text value, as in a messy CSV
        df.loc[0, "age"] = 99
        df.loc[1, "absences"] = "lots"
        out, report = cleaning.clean(df)
        self.assertTrue(np.isnan(out.loc[0, "age"]))
        self.assertTrue(np.isnan(out.loc[1, "absences"]))
        self.assertEqual(report["invalid_numeric_set_missing"], 2)

    def test_tc05_invalid_category_becomes_missing(self):
        df = raw_sample()
        df.loc[0, "Mjob"] = "astronaut"
        out, report = cleaning.clean(df)
        self.assertTrue(pd.isna(out.loc[0, "Mjob"]))
        self.assertEqual(report["invalid_categorical_set_missing"], 1)

    def test_tc06_rows_without_final_grade_dropped(self):
        df = raw_sample()
        df.loc[2, "G3"] = None
        out, report = cleaning.clean(df)
        self.assertEqual(len(out), 4)
        self.assertEqual(report["rows_without_G3_removed"], 1)

    def test_tc07_target_boundary_at_pass_mark(self):
        df = raw_sample(3)
        df["G3"] = [9, 10, 0]
        out, _ = cleaning.clean(df)
        self.assertEqual(out[config.TARGET].tolist(), [1, 0, 1])

    def test_tc08_full_data_is_clean(self):
        out, report = cleaning.clean(cleaning.load_raw())
        self.assertEqual(report["rows_out"], 649)
        self.assertEqual(report["missing_values_left"], 0)
        self.assertAlmostEqual(out[config.TARGET].mean(), 100 / 649, places=3)


class TestStorage(unittest.TestCase):
    def test_tc10_sqlite_round_trip(self):
        df, _ = cleaning.clean(raw_sample(10))
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "t.db"
            storage.save_students(df, db)
            back = storage.load_students(db)
            pd.testing.assert_frame_equal(df.reset_index(drop=True), back, check_dtype=False)

    def test_tc11_missing_database_gives_clear_error(self):
        with self.assertRaises(FileNotFoundError):
            storage.load_students(Path(tempfile.gettempdir()) / "does_not_exist_123.db")


class TestMetrics(unittest.TestCase):
    def test_tc20_metrics_match_hand_calculation(self):
        # TP=2, FN=1, FP=1, TN=4
        y_true = [1, 1, 1, 0, 0, 0, 0, 0]
        y_pred = [1, 1, 0, 1, 0, 0, 0, 0]
        m = evaluation.compute_metrics(y_true, y_pred)
        self.assertEqual((m["TP"], m["FN"], m["FP"], m["TN"]), (2, 1, 1, 4))
        self.assertAlmostEqual(m["accuracy"], 6 / 8)
        self.assertAlmostEqual(m["precision"], 2 / 3)
        self.assertAlmostEqual(m["recall"], 2 / 3)

    def test_tc21_no_positive_predictions_gives_zero_precision(self):
        m = evaluation.compute_metrics([1, 0, 0], [0, 0, 0])
        self.assertEqual(m["precision"], 0)


class TestModels(unittest.TestCase):
    """Train once on the real data (term1 scenario) and check model behaviour."""

    @classmethod
    def setUpClass(cls):
        df, _ = cleaning.clean(cleaning.load_raw())
        cls.df = df
        cls.X_train, cls.X_test, cls.y_train, cls.y_test = models.split(df, "term1")
        cls.trained = models.train_all(cls.X_train, cls.y_train, "term1")
        cls.best = models.select_best(cls.trained)

    def test_tc30_split_is_stratified_80_20(self):
        self.assertEqual(len(self.X_test), 130)
        self.assertAlmostEqual(self.y_train.mean(), self.y_test.mean(), delta=0.01)

    def test_tc31_no_overlap_between_train_and_test(self):
        self.assertEqual(len(set(self.X_train.index) & set(self.X_test.index)), 0)

    def test_tc32_sensitive_attribute_not_a_model_input(self):
        self.assertNotIn("sex", config.features_for("term1"))
        self.assertNotIn("sex", config.features_for("early"))

    def test_tc33_best_model_beats_majority_baseline(self):
        m = evaluation.compute_metrics(self.y_test, self.best.pipeline.predict(self.X_test))
        self.assertGreater(m["f1"], 0.5)          # baseline F1 is 0
        self.assertGreater(m["recall"], 0.5)

    def test_tc34_selection_uses_cross_validation_not_test_set(self):
        self.assertEqual(self.best.cv_f1, max(t.cv_f1 for t in self.trained))

    def test_tc35_training_is_reproducible(self):
        again = models.train_all(self.X_train, self.y_train, "term1")
        p1 = self.best.pipeline.predict_proba(self.X_test)
        p2 = models.select_best(again).pipeline.predict_proba(self.X_test)
        np.testing.assert_allclose(p1, p2)

    def test_tc36_missing_and_unknown_values_handled_by_pipeline(self):
        X = self.X_test.head(3).copy()
        X.iloc[0, 0] = np.nan
        X["Mjob"] = X["Mjob"].astype(object)
        X.loc[X.index[1], "Mjob"] = np.nan
        prob = self.best.pipeline.predict_proba(X)[:, 1]
        self.assertTrue(np.all((prob >= 0) & (prob <= 1)))

    def test_tc37_lower_g1_means_higher_risk(self):
        """Sanity (metamorphic) test: dropping G1 should not lower the risk."""
        row = self.X_test.head(1).copy()
        high, low = row.copy(), row.copy()
        high["G1"], low["G1"] = 16, 5
        p_high = self.best.pipeline.predict_proba(high)[0, 1]
        p_low = self.best.pipeline.predict_proba(low)[0, 1]
        self.assertGreaterEqual(p_low, p_high)


class TestPredictor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        df, _ = cleaning.clean(cleaning.load_raw())
        X_train, _, y_train, _ = models.split(df, "term1")
        lr = [m for m in models.train_all(X_train, y_train, "term1") if m.name == "Logistic Regression"][0]
        save_model(lr.pipeline, {"model": lr.name}, "term1", Path(cls.tmp.name))
        cls.p = RiskPredictor("term1", Path(cls.tmp.name))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_tc40_valid_record_gives_probability_and_band(self):
        r = self.p.predict_one({"G1": 15, "failures": 0, "absences": 2, "higher": "yes"})
        self.assertTrue(0 <= r["probability_at_risk"] <= 1)
        self.assertIn(r["risk_band"], ["Low", "Medium", "High"])

    def test_tc41_weak_student_flagged_strong_student_not(self):
        weak = self.p.predict_one({"G1": 6, "failures": 3, "absences": 20, "higher": "no"})
        strong = self.p.predict_one({"G1": 17, "failures": 0, "absences": 0, "higher": "yes"})
        self.assertEqual(weak["prediction"], config.POSITIVE_LABEL)
        self.assertEqual(strong["prediction"], config.NEGATIVE_LABEL)

    def test_tc42_out_of_range_rejected(self):
        with self.assertRaises(ValueError):
            self.p.predict_one({"G1": 25})

    def test_tc43_wrong_type_rejected(self):
        with self.assertRaises(ValueError):
            self.p.predict_one({"absences": "many"})

    def test_tc44_invalid_category_rejected(self):
        with self.assertRaises(ValueError):
            self.p.predict_one({"higher": "maybe"})

    def test_tc45_unknown_field_rejected(self):
        with self.assertRaises(ValueError):
            self.p.predict_one({"shoe_size": 42})

    def test_tc46_blank_fields_are_imputed(self):
        r = self.p.predict_one({"G1": 12})
        self.assertIn("absences", r["imputed_fields"])
        self.assertNotIn("G1", r["imputed_fields"])

    def test_tc47_batch_keeps_going_after_bad_row(self):
        df = pd.DataFrame([{"G1": 14, "failures": 0}, {"G1": 99, "failures": 0}])
        out = self.p.predict_batch(df)
        self.assertEqual(out.loc[0, "error"], "")
        self.assertIn("G1", out.loc[1, "error"])

    def test_tc48_missing_model_gives_clear_error(self):
        with self.assertRaises(FileNotFoundError):
            RiskPredictor("early", Path(self.tmp.name))

    def test_tc49_unknown_scenario_rejected(self):
        with self.assertRaises(ValueError):
            config.features_for("term9")


if __name__ == "__main__":
    unittest.main()
