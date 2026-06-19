from __future__ import annotations


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def write_neural_placeholder(path) -> None:
    path.write_text(
        "# Neural residual extension\n\n"
        "PyTorch is not installed in the current environment, so the default "
        "pipeline records this module as a reproducible extension rather than "
        "training it. Install `torch` and set `neural.enabled: true` to run "
        "the residual CNN experiments.\n",
        encoding="utf-8",
    )
