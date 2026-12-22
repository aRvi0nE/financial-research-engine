"""Verify what a portfolio reviewer runs from a fresh clone."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


class DemoTest(unittest.TestCase):
    def test_synthetic_controls_through_public_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results"
            scratch = Path(directory) / "scratch"
            process = subprocess.run(
                [
                    sys.executable, "run_engine.py",
                    "--config", "configs/demo_synthetic.py",
                    "--workers", "1", "--no-checkpoints",
                    "--scratch-dir", str(scratch),
                    "--output-dir", str(output),
                ],
                cwd=ROOT,
                env={**os.environ, "MPLBACKEND": "Agg"},
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            for name in ("positive_control", "negative_control"):
                runs = list((output / name).glob("engine_v3_*"))
                self.assertEqual(len(runs), 1)
                run = runs[0]
                summary = json.loads((run / "summary.json").read_text())
                self.assertEqual(summary["status"], "DEVELOPMENT_COMPLETE")
                self.assertFalse(summary["holdout_evaluated"])
                self.assertEqual(summary["fold_count"], 2)
                self.assertTrue((run / "manifest.json").is_file())
                self.assertTrue((run / "equity.png").is_file())
                if name == "positive_control":
                    for fold in summary["folds"]:
                        self.assertEqual(fold["execution_status"], "EVALUATED")
                        self.assertGreater(fold["representatives"], 0)
                        self.assertGreater(fold["new_parameter_tuples"], 0)
                    self.assertTrue((run / "fold_01" / "confirmation.csv").is_file())
                else:
                    for fold in summary["folds"]:
                        self.assertEqual(fold["representatives"], 0)
                        self.assertEqual(fold["execution_status"], "CASH")
                    np.testing.assert_allclose(pd.read_csv(run / "daily.csv").strategy, 1.0)


if __name__ == "__main__":
    unittest.main()
