from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.neural_residual import torch_available

if __name__ == "__main__":
    if not torch_available():
        raise SystemExit("PyTorch is not installed. Install torch and set neural.enabled=true in the config.")
    print("Neural residual training scaffold is ready; default project keeps it as an extension module.")
