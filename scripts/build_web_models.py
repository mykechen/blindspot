"""Make the browser copies of the models in web/models/ from the ones in models/.

    pip install onnx && python scripts/build_web_models.py

- YuNet is copied as is (230 KB).
- SFace (39 MB) is slimmed for download:
  1. Its weights are declared as graph inputs (an old exporter quirk), which stops
     onnxruntime from constant-folding them; that alone costs ~1.4x speed. Removed.
  2. Weights are stored as int8 with one scale per tensor, and a DequantizeLinear node
     turns them back into float32 when the model loads. 39 MB -> 10 MB. Embeddings stay
     within cosine 0.99 of the float model, far below anything that moves a match
     decision (the match line is 0.363), and enrollment and matching use the same model.

Run python download_models.py first if models/ is empty.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "models"
TARGET = ROOT / "web" / "models"
QUANTIZE_MIN_ELEMENTS = 1024  # small tensors (biases, norms) stay float


def slim_sface(source: Path, target: Path) -> None:
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.load(str(source))
    initializer_names = {init.name for init in model.graph.initializer}
    real_inputs = [i for i in model.graph.input if i.name not in initializer_names]
    del model.graph.input[:]
    model.graph.input.extend(real_inputs)

    initializers, dequantize = [], []
    for init in model.graph.initializer:
        weights = numpy_helper.to_array(init)
        if weights.dtype != np.float32 or weights.size < QUANTIZE_MIN_ELEMENTS:
            initializers.append(init)
            continue
        scale = float(np.abs(weights).max()) / 127.0 or 1.0
        quantized = np.clip(np.round(weights / scale), -127, 127).astype(np.int8)
        initializers += [
            numpy_helper.from_array(quantized, f"{init.name}_q"),
            numpy_helper.from_array(np.array(scale, np.float32), f"{init.name}_scale"),
            numpy_helper.from_array(np.array(0, np.int8), f"{init.name}_zero"),
        ]
        dequantize.append(helper.make_node(
            "DequantizeLinear", [f"{init.name}_q", f"{init.name}_scale", f"{init.name}_zero"], [init.name]))

    del model.graph.initializer[:]
    model.graph.initializer.extend(initializers)
    nodes = list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(dequantize + nodes)
    onnx.checker.check_model(model)
    onnx.save(model, str(target))


def main() -> None:
    yunet = SOURCE / "face_detection_yunet_2023mar.onnx"
    sface = SOURCE / "face_recognition_sface_2021dec.onnx"
    for path in (yunet, sface):
        if not path.is_file():
            sys.exit(f"missing {path}; run `python download_models.py` first")
    TARGET.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(yunet, TARGET / "yunet_2023mar.onnx")
    slim_sface(sface, TARGET / "sface_2021dec_int8w.onnx")
    for path in sorted(TARGET.glob("*.onnx")):
        print(f"{path.relative_to(ROOT)}  {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
