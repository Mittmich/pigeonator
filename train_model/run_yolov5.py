"""Run a yolov5 script (June 2024) with current NumPy and PyTorch, e.g. on Apple GPUs.

    python run_yolov5.py train.py --data dataset_v9/data.yaml --img 320 --device mps ...
    python run_yolov5.py val.py --weights model.onnx --img 320 --task test ...
"""
import os
import runpy
import sys

import numpy as np
import torch

# NumPy 2 removed np.trapz (used for mAP); np.trapezoid is the same function
if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid

# run ops MPS lacks on the CPU instead of failing
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
# yolov5 loads pickled checkpoints (yolov5s.pt); torch >= 2.6 refuses that by default
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

# yolov5 enables deterministic algorithms, but some ops in its loss have no
# deterministic MPS implementation and raise; warn instead
_use_deterministic = torch.use_deterministic_algorithms
torch.use_deterministic_algorithms = lambda mode, warn_only=False: _use_deterministic(mode, warn_only=True)

script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "yolov5", sys.argv[1])
sys.argv = [script] + sys.argv[2:]
runpy.run_path(script, run_name="__main__")
