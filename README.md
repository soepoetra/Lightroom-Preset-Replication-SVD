# Luminance-Based Adaptive Color Matrix Transformation Using SVD

A local Python CLI for an undergraduate Linear Algebra and Geometry paper. It
learns a luminance-dependent color transform from an original/edited training
pair and applies the same 27 coefficients to a different photograph.

The only implemented method is **Luminance-Weighted Adaptive Color Matrix
Transformation using Singular Value Decomposition**. The program approximates
the appearance of a Lightroom preset; it does not reproduce or claim knowledge
of Adobe Lightroom's proprietary algorithm or weighting functions.

## Installation

Use Python 3.10 or newer. Direct dependencies are NumPy, Pillow, Matplotlib, and
scikit-image. The application runs locally without APIs, GPU acceleration, or
machine learning frameworks. Internet access is only needed when installing
packages that are not already available.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\Activate.ps1
```

The examples below use `python`. In PowerShell, substitute
`.\.venv\Scripts\python.exe` if the environment is not activated. On macOS/Linux,
the environment interpreter is `.venv/bin/python`.

## Input images and running the CLI

Place your exported sRGB images in `dataset/`:

| File | Meaning |
| --- | --- |
| `A0.jpg` | Original training photograph |
| `B0.jpg` | Same photograph edited with the Lightroom preset |
| `A1.jpg` | A different original testing photograph |
| `B1_ref.jpg` | Testing photograph edited with that same preset |

From the project folder, run:

```powershell
python main.py
```

The terminal asks for four filenames and a new experiment name:

```text
Original training image (A0): A0.jpg
Edited training image (B0): B0.jpg
Original testing image (A1): A1.jpg
Lightroom reference image (B1_ref): B1_ref.jpg
Experiment name: warm_portrait
```

For the four images, Enter uses `A0.jpg`, `B0.jpg`, `A1.jpg`, or `B1_ref.jpg`
respectively. You may use other filenames: a bare name
such as `foto.jpg` is looked up in `dataset/`, and `foto` means `dataset/foto.jpg`.
Include the extension for PNG or JPEG files with a `.jpeg` extension. Full paths,
including quoted paths copied from File Explorer, are also accepted. Paths that
include a folder are used as entered. Relative paths are resolved from the
terminal's current directory; the program prints the full dataset location
before prompting. Missing files are reported with their full path,
then the program asks for that filename again. Ctrl+C cancels the session.

The experiment name is required and must be nonempty. Path separators (`/` and
`\`), `.`/`..`, control characters, and characters or reserved names invalid on
Windows are rejected. An existing experiment directory or file cannot be reused:
the terminal asks for another name. Each experiment is saved in its own directory
under `results/`. The full output directory is printed after a successful run.

You can also provide the filenames directly using the existing CLI arguments:

```powershell
python main.py --a0 dataset/A0.jpg --b0 dataset/B0.jpg --a1 dataset/A1.jpg --reference dataset/B1_ref.jpg --experiment warm_portrait --samples 100000 --seed 42 --batch-size 100000 --output results/
```

Only missing image/experiment arguments are prompted, so settings can be combined with
interactive input, for example `python main.py --samples 50000 --output results`.

Add `--show` to display the luminance plot and comparison interactively. Without this flag,
Matplotlib uses the headless Agg backend. Run `python main.py --help` for options.
The sample limit and prediction batch size default to 100,000; the seed defaults
to 42. Counts must be positive integers and the seed must be nonnegative.

JPG/JPEG and PNG inputs are supported, including mixed input formats. Prediction,
comparison, and luminance graph outputs always use PNG. The former `--format`
option has been removed so JPEG output cannot add compression error to evaluation.

The dimensions and pixel alignment must agree **within each pair**. Training
and testing images can have different sizes and aspect ratios. No image is
resized, interpolated, or averaged. A0 and A1 must depict different photographs;
the CLI rejects the same input path and identical decoded RGB images under
different filenames. It cannot determine whether different images depict the
same scene. Pixel alignment and consistent Lightroom export settings are the
researcher's responsibility.

Pillow decodes images into RGB, normalized to floating-point [0, 1]. Spatial
dimensions and row-major pixel order are preserved. Grayscale/palette inputs
are converted to RGB; alpha is discarded rather than composited. Input color
profiles are not transformed, so export into sRGB before use. Unsupported images,
missing files, dimension mismatches, and invalid CLI arguments produce readable
errors. Experiment directories are created exclusively, so previous results
cannot be overwritten. Existing images and older results are left in place.

## Outputs

For an experiment named `warm_portrait`:

```text
results/
  warm_portrait/
    warm_portrait_prediction.png
    warm_portrait_comparison.png
    warm_portrait_luminance_mse.png
    warm_portrait_luminance_mse.csv
    warm_portrait_evaluation.csv
    warm_portrait_X.csv
    warm_portrait_X.npy
```

The prediction preserves A1's dimensions. Comparison displays original A1,
Lightroom B1_ref, and the generated prediction, with Overall MSE and Mean Delta E.
The luminance PNG plots the 100 interval means without smoothing. Its CSV has
`bin_lower`, `bin_upper`, `bin_center`, `pixel_count`, and `mse` columns.

The evaluation CSV has one experiment row: `overall_mse`, `mean_delta_e`, pixel
counts, training/testing dimensions, sampling configuration, CIE76/D65 metadata,
numerical rank/tolerance, singular values, timings in seconds, and input paths.
Rank deficiency is handled through SVD and recorded in this CSV. The terminal
only prints the experiment name, testing resolution (width x height), sample and
pixel counts, Overall MSE, Mean Delta E, and the output directory.

Load X with `np.load('results/warm_portrait/warm_portrait_X.npy')` or
`np.loadtxt('results/warm_portrait/warm_portrait_X.csv', delimiter=',')`.
X is float64 with shape (9, 3). CSV comment headers start with `#` and describe
the exact row feature order and output RGB columns.

## Mathematical model

An H-by-W RGB image becomes an `(H*W, 3)` matrix. Image channel values are
normalized from 0–255 to 0–1. Each row represents one pixel.

### 1. Corresponding training samples

A single `np.random.default_rng(seed).choice(..., replace=False)` selects indices
from A0 and B0. The count is `min(sample_limit, H*W)`. If the limit covers the
whole image, all pixels are used in their original order. Testing and evaluation
always process every pixel; neither uses random sampling.

### 2. Relative luminance and tonal weights

For each normalized sRGB component c, calculate its linear value only to obtain
luminance:

```text
c_linear = c / 12.92                       if c <= 0.04045
c_linear = ((c + 0.055) / 1.055) ** 2.4    otherwise
L = 0.2126 R_linear + 0.7152 G_linear + 0.0722 B_linear
```

Compute triangular shadows, midtones, and highlights weights:

```text
ws = max(0, 1 - 2L)
wm = 1 - abs(2L - 1)
wh = max(0, 2L - 1)
```

Their centers are 0, 0.5, and 1. Weights are nonnegative and sum to one within
floating-point tolerance. These are design choices for this model, not a claim
about Lightroom internals.

### 3. Nine features

Use the original **nonlinear normalized sRGB** components as features, with this
exact order in both training and prediction:

```text
[R*ws, R*wm, R*wh, G*ws, G*wm, G*wh, B*ws, B*wm, B*wh]
```

NumPy broadcasts the products:

```python
expanded = (rgb[:, :, None] * weights[:, None, :]).reshape(-1, 9)
```

The expanded training matrix A has shape `(n, 9)`. The target B has shape `(n, 3)`.
The learned X has shape `(9, 3)`, containing 27 coefficients; its rows correspond
to features, not image pixels. There is no additional intercept column.

### 4. Explicit SVD least squares

Minimize the sum of squared residuals over training pixels and RGB channels:

```text
min_X ||A X - B||_F²
A = U Sigma V^T
tol = max(A.shape) * float64_epsilon * max(S)
S_inverse[i] = 1/S[i] if S[i] > tol, otherwise 0
X = Vt.T @ (S_inverse[:, None] * (U.T @ B))
```

The solver uses `np.linalg.svd(A, full_matrices=False)` and explicitly constructs
the least squares solution from its components, without `np.linalg.pinv()`,
`np.linalg.lstsq()`, full pseudoinverse matrices, or diagonal matrices. Training
uses float64. The numerical rank counts singular values greater than the
tolerance. A zero design matrix returns zero X with rank and tolerance zero.
Rank-deficient and underdetermined problems use the minimum-norm numerical
solution after discarding directions below the tolerance.

### 5. Prediction and reconstruction

Each batch of A1 uses the same luminance, weights, and features, then computes
`expanded_A1 @ X`. SVD is not repeated. Pixel order is preserved. Changing the
batch size yields equivalent results within floating-point tolerance.

The output is clipped to [0, 1], multiplied by 255, rounded with `np.round`,
converted to uint8, reshaped to A1's dimensions, and saved as a lossless PNG.
NumPy uses round-to-nearest with ties to even. Quantization and clipping are not
part of the training objective. Evaluation reads back this actual saved PNG.

## Evaluation and timing

B1_ref is first decoded after training and prediction finish. It is never
passed into `train()` or `predict()` and never influences X or the generated
image. Its sole uses are pair validation, evaluation, and the comparison plot.

There are three primary evaluations. Every one uses all corresponding pixels;
none performs random sampling. Prediction and reference are normalized nonlinear
sRGB in [0, 1], and prediction is read back after clipping/uint8 quantization.

### Overall MSE

```text
MSE = sum((saved_B1 / 255 - B1_ref / 255)²) / (3 * H * W)
```

Here the divisions describe normalization of the saved uint8 images; the
implementation receives already normalized arrays. Every pixel and all RGB
channels contribute, including pixels beyond the prediction or metric block
size. MSE is in normalized squared RGB units; it does not directly measure
perceived visual quality.

### Luminance-Based MSE Analysis

Compute L from the **original A1**, using `core.luminance.calculate_luminance()`.
For every corresponding output/reference pixel, calculate RGB error:

```text
pixel_error[i] = ((R_pred-R_ref)^2 + (G_pred-G_ref)^2 + (B_pred-B_ref)^2) / 3
```

Group pixels into 100 intervals of width 0.01: [0, 0.01), [0.01, 0.02), ...,
[0.99, 1]. Only the last interval includes its upper endpoint, so L=1 is counted.
`np.searchsorted` assigns indices, and `np.bincount` accumulates counts and error
sums efficiently per batch. Divide each sum by its count. Empty intervals have
`nan` in the CSV and gaps in the line graph; they do not imply zero error.
The graph uses bin centers on the X axis and RGB MSE on the Y axis. No smoothing
or missing-value interpolation is applied. This measures RGB error by source
luminance, not squared differences of luminance itself.

Two consistency relationships hold within floating-point tolerance:

```text
sum(bin_pixel_count) = H * W
sum(bin_mse * bin_pixel_count over occupied bins) / (H * W) = Overall MSE
```

### Mean Delta E (CIE76)

Convert the saved prediction and Lightroom reference to CIELAB with
`skimage.color.rgb2lab(..., illuminant='D65', observer='2')`. Both inputs use
normalized sRGB and the same D65 reference white / 2-degree standard observer.
The conversion handles sRGB linearization internally; the program does not
linearize these inputs beforehand. See the
[scikit-image color documentation](https://scikit-image.org/docs/stable/api/skimage.color.html#skimage.color.rgb2lab).

```text
DeltaE76[i] = sqrt((L*_pred-L*_ref)^2 + (a*_pred-a*_ref)^2 + (b*_pred-b*_ref)^2)
Mean Delta E = sum(DeltaE76[i]) / (H * W)
```

Each distance is Euclidean in Lab; the square root is taken per pixel before
averaging. Lab conversion and accumulation are batched to limit memory.
Delta E values are in Lab distance units, not normalized RGB squared units.
Lower means closer agreement under CIE76, but it does not guarantee equal
perceived visual quality or capture spatial differences.

### Additional computation times

All main algorithm durations use `time.perf_counter()` and are recorded in
seconds:

| Duration | Included computation |
| --- | --- |
| `training_seconds` | Sampling, luminance, weights, feature construction, validation, reduced SVD, coefficient solution |
| `prediction_seconds` | Output allocation, per-batch luminance, weights, features, validation, multiplication |
| `evaluation_seconds` | Array validation, Overall MSE, A1 luminance/bin analysis, Lab conversion and Mean CIE76 reduction |

Image loading, identical-image fingerprinting, clipping/quantization/encoding/saving,
output writing, plotting, and interactive display are outside these intervals.
These measurements describe algorithm computation, not total application time.
Results depend on sample count, batch size, CPU, numerical libraries, and system
load. Use consistent environments for timing experiments; timings are not
expected to be identical across runs.

Plots use the same dimensions, RGB [0, 1] display scale, and nearest-neighbor
display interpolation for all three images. Rendering onto a figure does not
change the original arrays used for evaluation.

## Memory behavior

Training expands only the sampled pixels and uses reduced SVD. Prediction
expands only the current batch; a full `(testing_pixels, 9)` allocation is never
needed. The outer loop is over batches, not individual pixels. MSE, luminance
binning, and Delta E also use blocks while accumulating every pixel. The bin
accumulators always have only 100 entries. Original training arrays are released
before testing arrays are loaded.

This is not an out-of-core image reader: normalized source/output/reference
images still occupy memory, using roughly 24 bytes per pixel per float64 RGB
array, plus temporary arrays and plotting memory. Large images require adequate
RAM even when feature expansion is batched.

## Tests

```powershell
python -m unittest discover -s tests -v
```

Tests cover RGB loading and pixel order, corresponding sampling, sRGB transfer
boundaries, luminance, tonal weights, exact feature order, analytical least
squares examples, full/rank-deficient/zero/underdetermined SVD inputs, matrix
shape, full versus batch prediction, reconstruction, all-pixel MSE, differing
training/testing resolutions, reference isolation, and CLI validation. A known
luminance-dependent transform is verified both with continuous data and with
quantized PNG pairs. The continuous test checks coefficient recovery; the PNG
test allows for export quantization. JPEG-input tests verify lossless PNG output,
dimensions, RGB decoding, and MSE against the saved output. Changing only the
testing reference must leave X and the generated image unchanged.
Interactive tests run real subprocesses with terminal input to verify defaults,
filenames without extensions, quoted paths, retries for missing files, partial
CLI arguments, and a clean exit when input is closed. Evaluation tests check zero
MSE/Delta E for identical images, agreement with established CIE76, L=0/L=1 bin
boundaries, empty-bin NaNs, total counts, count-weighted consistency with Overall
MSE, and pixels beyond one batch. Experiment tests reject invalid names, re-prompt
for used names, and verify that separate experiments cannot overwrite each other.

Test data is created inside temporary directories and removed automatically.
No demo images are written to `dataset/` or `results/`. These tests verify the
implementation; they do not establish accuracy on actual Lightroom edits.

## Project structure and function APIs

The repository contains source code, automated tests, documentation, and
`requirements.txt`. Input photographs, experiment results, the local `.venv`,
Python caches, temporary editor files, and exported `tonal_weights` paper figures
are excluded by `.gitignore`. They can remain on your computer. The `.gitkeep`
files retain the `dataset/` and `results/` directories in a fresh clone; add your
own photographs to `dataset/` before running the program.

```text
main.py                       CLI, orchestration, statistics, output files
core/
  image_io.py                 load_image, save_image, validate_pair
  sampling.py                 sample_corresponding
  luminance.py                calculate_luminance
  weighting.py                calculate_weights
  features.py                 expand_features, FEATURE_NAMES
  svd_solver.py               solve_svd
model/weighted_transform.py   train, predict
evaluation/
  metrics.py                  calculate_mse, calculate_luminance_mse, calculate_mean_delta_e
  visualization.py            save_comparison, save_luminance_mse
dataset/                      User-supplied image pairs
results/                      Generated artifacts
tests/                        unittest mathematical and integration tests
requirements.txt
```

`load_image(path)` returns `(pixels, height, width)`. `solve_svd(A, B)` and
`train(A0, B0, sample_count, seed)` return `(X, statistics)`. `predict(A1, X,
batch_size)` returns `(raw_predictions, statistics)`. `calculate_mse(predicted,
reference)` returns a scalar. Arrays passed to model functions have shape
`(pixel_count, 3)` and contain normalized floating-point RGB values.
`calculate_luminance_mse(original, predicted, reference, batch_size)` returns a
dictionary of five arrays of length 100. `calculate_mean_delta_e(predicted,
reference, batch_size)` returns a scalar. `run(args)` returns the experiment CSV
row as a dictionary; `args.output` is the results root and `args.experiment` is
the validated directory/file prefix.

## Limitations and research interpretation

The transform is pixel-wise and luminance-dependent. It cannot fully represent
masking, sharpening, grain, local contrast, neighborhood-dependent effects, or
geometric changes. Saturation/hue/tone operations outside the nine-feature model
may be approximated poorly. There is no bias term, so exact black maps to black.
Insufficient color/tonal variation can cause rank deficiency or weakly supported
coefficients. SVD handles numerical rank deficiency but cannot supply missing
color information. Clipping can also hide large raw prediction errors.

Photographs must be aligned within pairs, exported with the same intended
preset/settings, and treated consistently as sRGB. A training scene with narrow
color or luminance coverage may generalize poorly to the testing photograph.
Only measurements from actual supplied Lightroom pairs support experimental
claims. Replication accuracy is not guaranteed.
