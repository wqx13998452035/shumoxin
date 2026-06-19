from __future__ import annotations


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def write_neural_placeholder(path) -> None:
    path.write_text(
        "# 神经残差扩展\n\n"
        "当前环境未安装 PyTorch，因此默认流程只把该模块记录为可复现实验扩展，"
        "不进行实际训练。如需运行残差 CNN 实验，请安装 `torch` 并设置 "
        "`neural.enabled: true`。\n",
        encoding="utf-8",
    )
