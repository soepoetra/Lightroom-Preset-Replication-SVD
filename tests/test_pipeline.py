import contextlib
import csv
import inspect
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from core.image_io import load_image, save_image
from evaluation.metrics import calculate_mean_delta_e, calculate_mse
from tests.sample_data import generate_dataset
from main import create_parser, main, run
from model.weighted_transform import predict, train


class ImageAndPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_loading_preserves_rgb_and_pixel_order(self):
        pixels = np.array([[[255, 0, 10], [1, 128, 2]], [[20, 30, 40], [50, 60, 70]]], dtype=np.uint8)
        path = self.root / "input.png"
        Image.fromarray(pixels).save(path)
        rgb, height, width = load_image(path)
        self.assertEqual((height, width), (2, 2))
        np.testing.assert_array_equal(rgb, pixels.reshape(-1, 3) / 255.0)

    def test_loading_converts_grayscale_to_rgb(self):
        path = self.root / "gray.png"
        Image.fromarray(np.array([[0, 128, 255]], dtype=np.uint8)).save(path)
        rgb, height, width = load_image(path)
        self.assertEqual((height, width), (1, 3))
        np.testing.assert_array_equal(rgb, np.repeat([[0], [128], [255]], 3, axis=1) / 255)

    def test_reconstruction_preserves_dimensions_clips_and_rounds(self):
        raw = np.array([[-.1, .5, 1.2], [.1, .2, .3], [0, 1, 0], [1, 0, 1], [.2, .4, .6], [.8, .7, .9]])
        path = self.root / "saved.png"
        save_image(raw, 2, 3, path)
        loaded, height, width = load_image(path)
        self.assertEqual((height, width), (2, 3))
        np.testing.assert_array_equal(loaded, np.round(np.clip(raw, 0, 1) * 255) / 255)
        self.assertEqual(loaded[0, 1], 128 / 255)

    def test_image_errors_are_readable(self):
        with self.assertRaisesRegex(ValueError, "does not exist"):
            load_image(self.root / "missing.png")
        bad = self.root / "bad.png"
        bad.write_text("not an image", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Cannot read image"):
            load_image(bad)

    def make_args(self, output="results", experiment="warm_portrait"):
        data = generate_dataset(self.root / "data", image_format="png")
        return create_parser().parse_args([
            "--a0", str(data / "A0.png"), "--b0", str(data / "B0.png"),
            "--a1", str(data / "A1.png"), "--reference", str(data / "B1_ref.png"),
            "--output", str(self.root / output), "--experiment", experiment,
            "--samples", "12000", "--batch-size", "117",
        ])

    def quiet_run(self, args):
        with contextlib.redirect_stdout(io.StringIO()):
            return run(args)

    def test_synthetic_pipeline_different_resolutions_and_saved_output_mse(self):
        args = self.make_args()
        result = self.quiet_run(args)
        output = args.output / "warm_portrait"
        self.assertEqual({p.name for p in output.iterdir()}, {
            "warm_portrait_prediction.png", "warm_portrait_X.npy", "warm_portrait_X.csv",
            "warm_portrait_evaluation.csv", "warm_portrait_comparison.png",
            "warm_portrait_luminance_mse.csv", "warm_portrait_luminance_mse.png",
        })
        X = np.load(output / "warm_portrait_X.npy")
        self.assertEqual(X.shape, (9, 3))
        np.testing.assert_array_equal(np.loadtxt(output / "warm_portrait_X.csv", delimiter=","), X)
        expected = np.load(args.a0.parent / "known_X.npy")
        np.testing.assert_allclose(X, expected, atol=.003)
        generated, height, width = load_image(output / "warm_portrait_prediction.png")
        reference, _, _ = load_image(args.reference)
        self.assertEqual((height, width), (96, 144))
        self.assertLess(result["overall_mse"], 3e-6)
        self.assertEqual(result["overall_mse"], calculate_mse(generated, reference))
        self.assertAlmostEqual(result["mean_delta_e"], calculate_mean_delta_e(generated, reference), places=12)
        with (output / "warm_portrait_evaluation.csv").open(newline="", encoding="utf-8") as stream:
            row = next(csv.DictReader(stream))
        self.assertEqual(float(row["overall_mse"]), result["overall_mse"])
        self.assertEqual(float(row["mean_delta_e"]), result["mean_delta_e"])
        self.assertEqual(int(row["evaluated_pixels"]), height * width)
        for duration in ("training_seconds", "prediction_seconds", "evaluation_seconds"):
            self.assertGreaterEqual(float(row[duration]), 0)
        for suffix in ("prediction", "comparison", "luminance_mse"):
            with Image.open(output / f"warm_portrait_{suffix}.png") as image:
                self.assertEqual(image.format, "PNG")
                image.verify()
        bins = np.genfromtxt(output / "warm_portrait_luminance_mse.csv", delimiter=",", names=True)
        self.assertEqual(len(bins), 100)
        self.assertEqual(int(bins["pixel_count"].sum()), height * width)
        occupied = bins["pixel_count"] > 0
        self.assertTrue(np.isnan(bins["mse"][~occupied]).all())
        weighted_mse = np.sum(bins["pixel_count"][occupied] * bins["mse"][occupied]) / (height * width)
        self.assertAlmostEqual(weighted_mse, result["overall_mse"], places=15)

    def test_reference_never_reaches_training_or_prediction_and_cannot_change_X(self):
        args = self.make_args()
        real_train, real_predict = train, predict
        with patch("main.train", wraps=real_train) as training, patch("main.predict", wraps=real_predict) as prediction:
            self.quiet_run(args)
        self.assertEqual(tuple(inspect.signature(train).parameters), ("A0", "B0", "sample_count", "seed"))
        self.assertEqual(tuple(inspect.signature(predict).parameters), ("A1", "X", "batch_size"))
        self.assertEqual(len(training.call_args.args), 4)
        self.assertEqual(len(prediction.call_args.args), 3)
        for call in (training.call_args, prediction.call_args):
            self.assertFalse(call.kwargs)
        output = args.output / "warm_portrait"
        first_X = np.load(output / "warm_portrait_X.npy")
        first_output = (output / "warm_portrait_prediction.png").read_bytes()
        first_row = next(csv.DictReader((output / "warm_portrait_evaluation.csv").read_text().splitlines()))
        save_image(np.zeros((96 * 144, 3)), 96, 144, args.reference)
        args.output = self.root / "changed_reference_results"
        self.quiet_run(args)
        output = args.output / "warm_portrait"
        np.testing.assert_array_equal(np.load(output / "warm_portrait_X.npy"), first_X)
        self.assertEqual((output / "warm_portrait_prediction.png").read_bytes(), first_output)
        second_row = next(csv.DictReader((output / "warm_portrait_evaluation.csv").read_text().splitlines()))
        self.assertNotEqual(first_row["overall_mse"], second_row["overall_mse"])
        self.assertNotEqual(first_row["mean_delta_e"], second_row["mean_delta_e"])

    def test_mismatched_training_and_testing_pairs(self):
        for input_name, message in (("b0", "Training A0/B0"), ("reference", "Testing A1/B1_ref")):
            with self.subTest(pair=input_name):
                args = self.make_args()
                save_image(np.zeros((6, 3)), 2, 3, getattr(args, input_name))
                with self.assertRaisesRegex(ValueError, message):
                    self.quiet_run(args)
                self.assertFalse(args.output.exists())

    def test_identical_originals_rejected_even_with_different_names(self):
        args = self.make_args()
        args.a1.write_bytes(args.a0.read_bytes())
        with self.assertRaisesRegex(ValueError, "identical RGB pixels"):
            self.quiet_run(args)

    def test_reusing_experiment_name_cannot_overwrite_results(self):
        args = self.make_args()
        self.quiet_run(args)
        output = args.output / "warm_portrait"
        snapshot = {path.name: path.read_bytes() for path in output.iterdir()}
        with self.assertRaisesRegex(ValueError, "already used"):
            self.quiet_run(args)
        self.assertEqual(snapshot, {path.name: path.read_bytes() for path in output.iterdir()})

    def test_different_experiment_names_preserve_existing_experiment(self):
        args = self.make_args(experiment="first")
        self.quiet_run(args)
        first_output = args.output / "first"
        snapshot = {path.name: path.read_bytes() for path in first_output.iterdir()}
        args.experiment = "second"
        self.quiet_run(args)
        self.assertEqual(snapshot, {path.name: path.read_bytes() for path in first_output.iterdir()})
        self.assertTrue((args.output / "second" / "second_prediction.png").is_file())

    def test_invalid_experiment_names_do_not_create_output_directories(self):
        args = self.make_args()
        for name in ("", "   ", ".", "..", "../escape", "sub/folder", "sub\\folder", "a:b", "CON", "name."):
            with self.subTest(name=name):
                args.experiment = name
                with self.assertRaisesRegex(ValueError, "Experiment name"):
                    self.quiet_run(args)
                self.assertFalse(args.output.exists())

    def test_identity_png_pipeline_has_zero_mse_and_delta_e(self):
        args = self.make_args()
        args.b0.write_bytes(args.a0.read_bytes())
        args.reference.write_bytes(args.a1.read_bytes())
        result = self.quiet_run(args)
        self.assertEqual(result["overall_mse"], 0)
        self.assertAlmostEqual(result["mean_delta_e"], 0, places=12)

    def test_invalid_cli_arguments(self):
        for flag, value in (("--samples", "0"), ("--batch-size", "-3"), ("--seed", "-1"), ("--samples", "abc")):
            with self.subTest(flag=flag, value=value), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    create_parser().parse_args(["--a0", "a", "--b0", "b", "--a1", "c", "--reference", "d", flag, value])
                self.assertEqual(error.exception.code, 2)

    def test_cli_missing_image_error_has_no_traceback(self):
        error_output = io.StringIO()
        with contextlib.redirect_stderr(error_output), self.assertRaises(SystemExit) as error:
            main(["--a0", "missing.png", "--b0", "b", "--a1", "c", "--reference", "d", "--experiment", "missing_test"])
        self.assertEqual(error.exception.code, 1)
        self.assertIn("does not exist", error_output.getvalue())
        self.assertNotIn("Traceback", error_output.getvalue())

    def test_cli_runs_as_a_subprocess(self):
        args = self.make_args()
        project = Path(__file__).resolve().parents[1]
        completed = subprocess.run([
            sys.executable, str(project / "main.py"),
            "--a0", str(args.a0), "--b0", str(args.b0), "--a1", str(args.a1),
            "--reference", str(args.reference), "--output", str(args.output),
            "--batch-size", "500", "--experiment", "warm_portrait",
        ], capture_output=True, text=True, cwd=project, check=False)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("Experiment Results", completed.stdout)
        self.assertIn("Overall MSE", completed.stdout)
        self.assertIn("Mean Delta E", completed.stdout)
        self.assertNotIn("Singular values", completed.stdout)

    def test_jpeg_inputs_produce_png_and_metrics_use_saved_pixels(self):
        args = self.make_args()
        data = generate_dataset(self.root / "jpeg_data")
        args.a0, args.b0 = data / "A0.jpg", data / "B0.jpg"
        args.a1, args.reference = data / "A1.jpg", data / "B1_ref.jpg"
        result = self.quiet_run(args)
        self.assertEqual(result["output_format"], "png")
        output = args.output / "warm_portrait"
        for filename in ("warm_portrait_prediction.png", "warm_portrait_comparison.png"):
            with Image.open(output / filename) as image:
                self.assertEqual(image.format, "PNG")
                image.verify()
        generated, height, width = load_image(output / "warm_portrait_prediction.png")
        reference, _, _ = load_image(args.reference)
        self.assertEqual((height, width), (96, 144))
        self.assertEqual(result["overall_mse"], calculate_mse(generated, reference))
        self.assertLess(result["overall_mse"], .001)

    def test_jpeg_reconstruction_and_loading_match_pillow(self):
        pixels = np.random.default_rng(3).random((63, 3))
        for extension in ("jpg", "jpeg", "JPG"):
            with self.subTest(extension=extension):
                path = self.root / f"saved.{extension}"
                save_image(pixels, 7, 9, path)
                loaded, height, width = load_image(path)
                self.assertEqual((height, width), (7, 9))
                with Image.open(path) as image:
                    self.assertEqual(image.format, "JPEG")
                    expected = np.asarray(image.convert("RGB")).reshape(-1, 3) / 255.0
                np.testing.assert_array_equal(loaded, expected)


if __name__ == "__main__":
    unittest.main()
