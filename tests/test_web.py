"""
COMP09118_CW_CAMPUSxx_LastName_BannerID
System tests of the web interface through HTTP (Flask test client).
Uses the models and results produced by 'python main.py pipeline'.
"""
import io
import unittest

from analyser import config
from analyser.web import create_app


@unittest.skipUnless((config.MODELS_DIR / "model_term1.joblib").exists(),
                     "run 'python main.py pipeline' first")
class TestWeb(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = create_app().test_client()

    def test_tc60_all_pages_load(self):
        for url in ["/", "/predict", "/predict?scenario=early", "/batch", "/results", "/data"]:
            with self.subTest(url=url):
                self.assertEqual(self.client.get(url).status_code, 200)

    def test_tc61_predict_weak_student_high_risk(self):
        r = self.client.post("/predict", data={"scenario": "term1", "G1": "6", "failures": "3",
                                               "absences": "20", "higher": "no"})
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"High risk", r.data)
        self.assertIn(b"At risk", r.data)

    def test_tc62_predict_strong_student_low_risk(self):
        r = self.client.post("/predict", data={"scenario": "term1", "G1": "17", "failures": "0",
                                               "absences": "0", "higher": "yes"})
        self.assertIn(b"Low risk", r.data)

    def test_tc63_invalid_input_shows_message(self):
        r = self.client.post("/predict", data={"scenario": "term1", "G1": "25"})
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"G1 must be between 0 and 20", r.data)

    def test_tc64_early_scenario_has_no_grade_field(self):
        r = self.client.get("/predict?scenario=early")
        self.assertNotIn(b'name="G1"', r.data)

    def test_tc65_batch_upload_and_download(self):
        csv = b"G1,failures,absences,higher\n15,0,2,yes\n5,2,15,no\n99,0,0,yes\n"
        r = self.client.post("/batch", data={"scenario": "term1", "file": (io.BytesIO(csv), "class.csv")},
                             content_type="multipart/form-data")
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"G1 must be between 0 and 20", r.data)       # bad row reported
        token = r.data.split(b"/batch/download/")[1].split(b'"')[0].decode()
        d = self.client.get(f"/batch/download/{token}")
        self.assertEqual(d.status_code, 200)
        self.assertEqual(d.data.decode().count("\n"), 4)              # header + 3 rows

    def test_tc66_batch_rejects_non_csv_and_empty(self):
        r = self.client.post("/batch", data={"file": (io.BytesIO(b"x"), "notes.txt")},
                             content_type="multipart/form-data")
        self.assertEqual(r.status_code, 400)
        r = self.client.post("/batch", data={}, content_type="multipart/form-data")
        self.assertEqual(r.status_code, 400)

    def test_tc67_only_known_figures_served(self):
        r = self.client.get("/figures/swot.png")
        self.assertEqual(r.status_code, 200)
        r.close()
        self.assertEqual(self.client.get("/figures/..%2Fmetrics.csv").status_code, 404)
        self.assertEqual(self.client.get("/figures/secret.png").status_code, 404)

    def test_tc68_unknown_download_token_404(self):
        self.assertEqual(self.client.get("/batch/download/nope").status_code, 404)


if __name__ == "__main__":
    unittest.main()
