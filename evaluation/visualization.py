"""Side-by-side comparison using the same fixed RGB display scale."""


def save_comparison(original, reference, generated, height, width, mse, path, show=False, mean_delta_e=None):
    # Select a headless backend before importing pyplot for local CLI runs.
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    for axis, pixels, title in zip(
        axes, (original, reference, generated),
        ("Original testing image (A1)", "Lightroom reference (B1_ref)", "Generated output (B1)"),
    ):
        axis.imshow(pixels.reshape(height, width, 3), vmin=0, vmax=1, interpolation="nearest")
        axis.set_title(title)
        axis.axis("off")
    title = f"Luminance-weighted adaptive color transform | MSE = {mse:.8g}"
    if mean_delta_e is not None:
        title += f" | Mean Delta E (CIE76) = {mean_delta_e:.6g}"
    figure.suptitle(title)
    figure.savefig(path, format="png", dpi=150)
    if show:
        plt.show()
    plt.close(figure)


def save_luminance_mse(bins, path, show=False):
    """Plot the measured bin means directly; NaNs leave gaps for empty bins."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
    axis.plot(bins["bin_center"], bins["mse"], marker=".", markersize=4, linewidth=1)
    axis.set_xlabel("Relative luminance of original testing image (A1)")
    axis.set_ylabel("RGB MSE")
    axis.set_title("RGB MSE by original-image luminance (100 intervals)")
    axis.set_xlim(0, 1)
    axis.set_ylim(bottom=0)
    axis.grid(True, alpha=0.3)
    figure.savefig(path, format="png", dpi=150)
    if show:
        plt.show()
    plt.close(figure)
