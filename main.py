"""Local CLI for luminance-weighted Lightroom preset approximation."""

import argparse
import csv
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np

from core.features import FEATURE_NAMES
from core.image_io import load_image, save_image, validate_pair
from evaluation.metrics import calculate_luminance_mse, calculate_mean_delta_e, calculate_mse
from evaluation.visualization import save_comparison, save_luminance_mse
from model.weighted_transform import predict, train


def positive_integer(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def nonnegative_integer(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return number


def validate_experiment_name(value):
    """Keep the experiment within one portable directory and filename prefix."""
    name = value.strip()
    reserved_names = {"CON", "PRN", "AUX", "NUL"}
    reserved_names.update(f"{prefix}{number}" for prefix in ("COM", "LPT") for number in range(1, 10))
    if (not name or name in (".", "..") or name.endswith(".")
            or any(character in '<>:"/\\|?*' or ord(character) < 32 for character in name)
            or name.split(".")[0].upper() in reserved_names):
        raise ValueError("Experiment name must be nonempty and contain no path separators or invalid filename characters.")
    return name


def create_parser():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Jalankan tanpa argumen gambar untuk memasukkan nama foto melalui terminal.",
    )
    parser.add_argument("--a0", type=Path, help="Original training image (prompted if omitted)")
    parser.add_argument("--b0", type=Path, help="Edited training image (prompted if omitted)")
    parser.add_argument("--a1", type=Path, help="Different original testing photograph (prompted if omitted)")
    parser.add_argument("--reference", type=Path, help="Lightroom testing reference, evaluation only (prompted if omitted)")
    parser.add_argument("--output", type=Path, default=Path("results"), help="Output directory (default: results)")
    parser.add_argument("--experiment", help="New experiment name (prompted if omitted); all output images use PNG")
    parser.add_argument("--samples", type=positive_integer, default=100_000, help="Maximum training pixels (default: 100000)")
    parser.add_argument("--seed", type=nonnegative_integer, default=42, help="Sampling seed (default: 42)")
    parser.add_argument("--batch-size", type=positive_integer, default=100_000, help="Prediction pixels per batch (default: 100000)")
    parser.add_argument("--show", action="store_true", help="Also display comparison and luminance plots interactively")
    return parser


def prompt_image_path(label, default_name):
    """Read a filename, or a path, and retry until the file exists."""
    while True:
        name = input(f"{label}: ").strip() or default_name
        # Accept quoted paths copied from File Explorer, including spaces.
        if len(name) >= 2 and name[0] == name[-1] and name[0] in ('"', "'"):
            name = name[1:-1]
        path = Path(name).expanduser()
        if not path.suffix:
            path = path.with_suffix(".jpg")
        if not path.is_absolute() and path.parent == Path("."):
            path = Path("dataset") / path
        if path.is_file():
            return path
        print(f"File tidak ditemukan: {path.resolve()}")
        print("Periksa nama dan lokasi file, lalu masukkan kembali.")


def request_missing_images(args):
    """Prompt only for images that were not supplied as CLI arguments."""
    image_inputs = (
        ("a0", "Original training image (A0)", "A0.jpg"),
        ("b0", "Edited training image (B0)", "B0.jpg"),
        ("a1", "Original testing image (A1)", "A1.jpg"),
        ("reference", "Lightroom reference image (B1_ref)", "B1_ref.jpg"),
    )
    if all(getattr(args, field) is not None for field, _, _ in image_inputs):
        return
    print(f"Folder foto: {Path('dataset').resolve()}")
    print("Masukkan nama file atau path lengkap. Nama tanpa ekstensi memakai .jpg.")
    print("Enter memakai A0.jpg, B0.jpg, A1.jpg, dan B1_ref.jpg sesuai urutan.\n")
    for field, label, default_name in image_inputs:
        if getattr(args, field) is None:
            setattr(args, field, prompt_image_path(label, default_name))


def prompt_experiment_name(output, name=None):
    """Ask for a valid unused name, including when a supplied name is taken."""
    while True:
        if name is None:
            name = input("Experiment name: ")
        try:
            name = validate_experiment_name(name)
        except ValueError as exc:
            print(exc)
            name = None
            continue
        if (output / name).exists():
            print(f"Experiment name '{name}' is already used. Please choose another name.")
            name = None
            continue
        return name


def image_fingerprint(pixels, height, width):
    """Detect identical decoded originals, even if their filenames differ."""
    return height, width, hashlib.sha256(memoryview(pixels)).digest()


def run(args):
    name = validate_experiment_name(args.experiment)
    experiment_dir = args.output / name
    if experiment_dir.exists():
        raise ValueError(f"Experiment name '{name}' is already used. Please choose another name.")
    # Prevent output filenames from overwriting any input image.
    input_paths = (args.a0, args.b0, args.a1, args.reference)
    generated_name = f"{name}_prediction.png"
    comparison_name = f"{name}_comparison.png"
    output_names = (generated_name, comparison_name, f"{name}_X.npy", f"{name}_X.csv",
                    f"{name}_evaluation.csv", f"{name}_luminance_mse.csv", f"{name}_luminance_mse.png")
    output_paths = {(experiment_dir / filename).resolve() for filename in output_names}
    for path in input_paths:
        if not path.is_file():
            raise ValueError(f"Image file does not exist: {path}")
        if path.resolve() in output_paths:
            raise ValueError(f"An output would overwrite an input image: {path}")
    if args.a0.resolve() == args.a1.resolve():
        raise ValueError("A0 and A1 must represent different photographs.")

    A0, train_height, train_width = load_image(args.a0)
    B0, target_height, target_width = load_image(args.b0)
    validate_pair((train_height, train_width), (target_height, target_width), "Training A0/B0")
    training_fingerprint = image_fingerprint(A0, train_height, train_width)
    X, training = train(A0, B0, args.samples, args.seed)
    del A0, B0

    A1, height, width = load_image(args.a1)
    if image_fingerprint(A1, height, width) == training_fingerprint:
        raise ValueError("A0 and A1 contain identical RGB pixels; use different photographs.")
    raw_prediction, prediction = predict(A1, X, args.batch_size)

    # The reference is first decoded after training and prediction are finished.
    reference, ref_height, ref_width = load_image(args.reference)
    validate_pair((height, width), (ref_height, ref_width), "Testing A1/B1_ref")
    args.output.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also prevents overwrite if another run takes this name.
    experiment_dir.mkdir(exist_ok=False)
    save_image(raw_prediction, height, width, experiment_dir / generated_name)
    del raw_prediction
    generated, _, _ = load_image(experiment_dir / generated_name)
    start = perf_counter()
    mse = calculate_mse(generated, reference)
    luminance_bins = calculate_luminance_mse(A1, generated, reference, args.batch_size)
    mean_delta_e = calculate_mean_delta_e(generated, reference, args.batch_size)
    evaluation_seconds = perf_counter() - start

    np.save(experiment_dir / f"{name}_X.npy", X)
    # A numeric 9x3 CSV can be read with np.loadtxt(..., delimiter=',').
    # Comments retain the exact feature order and output channel meanings.
    np.savetxt(
        experiment_dir / f"{name}_X.csv", X, delimiter=",", fmt="%.18e",
        header="columns: output_R,output_G,output_B\nrows: " + ",".join(FEATURE_NAMES),
    )
    row = {
        "experiment_name": name,
        "overall_mse": mse,
        "mean_delta_e": mean_delta_e,
        "evaluated_pixels": len(generated),
        "height": height,
        "width": width,
        "training_pixels": training["training_pixels"],
        "sampled_pixels": training["sampled_pixels"],
        "sample_limit": args.samples,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "output_format": "png",
        "reference_white": "D65",
        "lab_observer": "2",
        "delta_e_method": "CIE76",
        "training_height": train_height,
        "training_width": train_width,
        "numerical_rank": training["rank"],
        "numerical_tolerance": training["tolerance"],
        "training_seconds": training["training_seconds"],
        "prediction_seconds": prediction["prediction_seconds"],
        "evaluation_seconds": evaluation_seconds,
        "a0": str(args.a0.resolve()),
        "b0": str(args.b0.resolve()),
        "a1": str(args.a1.resolve()),
        "reference": str(args.reference.resolve()),
    }
    row.update({f"singular_value_{index + 1}": value for index, value in enumerate(training["singular_values"])})
    with (experiment_dir / f"{name}_evaluation.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    with (experiment_dir / f"{name}_luminance_mse.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(luminance_bins.keys())
        writer.writerows(zip(*luminance_bins.values()))
    save_luminance_mse(luminance_bins, experiment_dir / f"{name}_luminance_mse.png", args.show)
    save_comparison(A1, reference, generated, height, width, mse,
                    experiment_dir / comparison_name, args.show, mean_delta_e=mean_delta_e)

    print("\nExperiment Results")
    print("------------------------------")
    print(f"Experiment name : {name}")
    print(f"Image resolution: {width} x {height}")
    print(f"Training samples: {training['sampled_pixels']}")
    print(f"Evaluated pixels: {len(generated)}")
    print(f"\nOverall MSE     : {mse:.12g}")
    print(f"Mean Delta E    : {mean_delta_e:.12g} (CIE76)")
    print("\nLuminance MSE graph saved.")
    print(f"All results saved to {experiment_dir.resolve()}")
    return row


def main(argv=None):
    parser = create_parser()
    args = parser.parse_args(argv)
    try:
        request_missing_images(args)
        args.experiment = prompt_experiment_name(args.output, args.experiment)
        run(args)
    except EOFError:
        parser.exit(1, "Input terminal terhenti. Jalankan kembali dan lengkapi masukan.\n")
    except KeyboardInterrupt:
        parser.exit(130, "\nProses dibatalkan.\n")
    except (ValueError, OSError, np.linalg.LinAlgError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
