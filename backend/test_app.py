import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import app

class TestLearned(unittest.TestCase):
    def test_valid_sample(self):
        self.assertTrue(app.valid_sample({"label": "bangla_7", "features": [0.0]*784}))
        self.assertFalse(app.valid_sample({"label": "bangla_11", "features": [0.0]*784}))
        self.assertFalse(app.valid_sample({"label": "english_3", "features": [0.0]*10}))
        self.assertFalse(app.valid_sample({"label": "english_3", "features": [2.0]*784}))
        self.assertFalse(app.valid_sample({"label": "english_3", "features": [True]*784}))

if __name__ == "__main__":
    unittest.main()
