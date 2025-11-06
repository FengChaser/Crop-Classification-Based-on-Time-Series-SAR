import os
from typing import Dict, Sequence, Optional


def save_training_curves(
    history: Dict[str, Sequence[float]],
    save_dir: str,
    epoch: int,
    fname: Optional[str] = None,
) -> str:
    """Save training/validation curves image.

    history keys expected:
    - 'train_loss', 'val_loss'
    - 'mIoU', 'pixel_acc', 'macro_f1' (optional but recommended)

    Returns the saved file path.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(save_dir, exist_ok=True)
    epochs = range(1, len(history.get("train_loss", [])) + 1)

    fig, axs = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

    # Loss curves
    axs[0].plot(epochs, history.get("train_loss", []), label="train_loss")
    axs[0].plot(epochs, history.get("val_loss", []), label="val_loss")
    axs[0].set_ylabel("loss")
    axs[0].legend()

    # Metric curves
    if "mIoU" in history:
        axs[1].plot(epochs, history.get("mIoU", []), label="mIoU")
    if "pixel_acc" in history:
        axs[1].plot(epochs, history.get("pixel_acc", []), label="PA")
    if "macro_f1" in history:
        axs[1].plot(epochs, history.get("macro_f1", []), label="F1")
    axs[1].set_xlabel("epoch")
    axs[1].set_ylabel("metric")
    axs[1].legend()

    plt.tight_layout()
    if fname is None:
        fname = f"curve_epoch_{epoch:03d}.png"
    out_path = os.path.join(save_dir, fname)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path