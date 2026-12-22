"""Exercise terminal input through real subprocesses and temporary images."""

import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tests.sample_data import generate_dataset


class InteractiveTerminalTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.data = generate_dataset(self.root / "dataset")
        self.script = Path(__file__).resolve().parents[1] / "main.py"

    def run_terminal(self, answers, *arguments):
        return subprocess.run(
            [sys.executable, str(self.script), *arguments],
            input=answers, capture_output=True, text=True, cwd=self.root,
            timeout=60, check=False,
        )

    def assert_outputs(self, completed):
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        output = self.root / "results" / "warm_portrait"
        self.assertTrue(output.is_dir(), f"Experiment results were not saved to {output}")
        self.assertEqual({file.name for file in output.iterdir()},
                         {"warm_portrait_prediction.png", "warm_portrait_X.npy", "warm_portrait_X.csv",
                          "warm_portrait_comparison.png", "warm_portrait_evaluation.csv",
                          "warm_portrait_luminance_mse.png", "warm_portrait_luminance_mse.csv"})
        with (output / "warm_portrait_evaluation.csv").open(newline="", encoding="utf-8") as stream:
            row = next(csv.DictReader(stream))
        self.assertEqual(Path(row["a0"]), self.data / "A0.jpg")
        self.assertEqual(Path(row["reference"]), self.data / "B1_ref.jpg")
        self.assertIn("Overall MSE", completed.stdout)
        self.assertIn("Mean Delta E", completed.stdout)
        self.assertIn(str(output.resolve()), completed.stdout)

    def test_enter_uses_default_names_without_cli_arguments(self):
        completed = self.run_terminal("\n\n\n\nwarm_portrait\n")
        self.assert_outputs(completed)
        self.assertIn("Original training image (A0):", completed.stdout)
        self.assertIn("Edited training image (B0):", completed.stdout)
        self.assertIn("Original testing image (A1):", completed.stdout)
        self.assertIn("Lightroom reference image (B1_ref):", completed.stdout)
        self.assertIn("Experiment name:", completed.stdout)

    def test_bare_names_without_extensions_are_found_in_dataset(self):
        completed = self.run_terminal("A0\nB0\nA1\nB1_ref\nwarm_portrait\n")
        self.assert_outputs(completed)

    def test_invalid_filename_is_retried_then_accepts_quoted_absolute_paths(self):
        answers = "missing.jpg\n" + "\n".join(
            f'"{self.data / name}"' for name in ("A0.jpg", "B0.jpg", "A1.jpg", "B1_ref.jpg")
        ) + "\nwarm_portrait\n"
        completed = self.run_terminal(answers)
        self.assert_outputs(completed)
        self.assertIn("File tidak ditemukan:", completed.stdout)
        self.assertIn(str((self.data / "missing.jpg").resolve()), completed.stdout)

    def test_only_missing_image_arguments_are_prompted(self):
        completed = self.run_terminal(
            "A1.jpg\nB1_ref.jpg\nwarm_portrait\n", "--a0", str(self.data / "A0.jpg"),
            "--b0", str(self.data / "B0.jpg"), "--samples", "500",
        )
        self.assert_outputs(completed)
        self.assertNotIn("Original training image (A0):", completed.stdout)
        self.assertNotIn("Edited training image (B0):", completed.stdout)
        self.assertIn("Original testing image (A1):", completed.stdout)

    def test_empty_path_separator_and_used_experiment_names_are_reprompted(self):
        used = self.root / "results" / "old_experiment"
        used.mkdir(parents=True)
        previous_result = used / "old_experiment_prediction.png"
        previous_result.write_bytes(b"previous experiment must remain unchanged")
        answers = "\n\n\n\n\n../escape\nsub/folder\nsub\\folder\nold_experiment\nwarm_portrait\n"
        completed = self.run_terminal(answers)
        self.assert_outputs(completed)
        self.assertEqual(previous_result.read_bytes(), b"previous experiment must remain unchanged")
        self.assertFalse((self.root / "escape").exists())
        self.assertIn("already used", completed.stdout)

    def test_closed_input_stops_cleanly_without_traceback(self):
        completed = self.run_terminal("")
        self.assertEqual(completed.returncode, 1, completed.stderr)
        self.assertIn("Input terminal terhenti", completed.stderr)
        self.assertNotIn("Traceback", completed.stderr)
        self.assertFalse((self.root / "results").exists())


if __name__ == "__main__":
    unittest.main()
