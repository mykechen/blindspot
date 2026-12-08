"""Make the browser copies of the models in web/models/ from the ones in models/.

    pip install onnx onnxruntime && python scripts/build_web_models.py

- YuNet is copied as is (230 KB). It runs unchanged on both backends.
- SFace (39 MB) gets two browser versions, one per onnxruntime-web backend:

  sface_2021dec_int8w.onnx (CPU / WebAssembly, 10 MB)
    Weights stored as int8 with one scale per tensor; a DequantizeLinear node turns
    them back into float32 when the model loads. Embeddings stay within cosine 0.99 of
    the float model, far below anything that moves a match decision (the line is 0.363).

  sface_2021dec_fp16w_gpu.onnx (WebGPU, 19 MB)
    onnxruntime's WebGPU backend crashes on the original graph and on int8 weights, so:
    PRelu becomes Relu(x) - slope * Relu(-x), BatchNormalization becomes a multiply and
    an add, Dropout (a no-op at inference) is removed, and weights are stored as float16
    with a Cast back to float32. Same maths: cosine 1.0 against the original.

Both also drop SFace's weights from the graph inputs (an old exporter quirk that stops
onnxruntime from constant-folding them; ~1.4x speed).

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
LARGE_TENSOR = 1024  # small tensors (biases, norms, slopes) stay float32
# The check runs on random noise, a harsher input than faces: int8w scores ~0.98 on it but
# >= 0.99 on real face crops. The point is to catch a broken rewrite, not to grade accuracy.
MIN_COSINE = {"sface_2021dec_int8w.onnx": 0.97, "sface_2021dec_fp16w_gpu.onnx": 0.9999}


def load_sface(source: Path):
    import onnx

    model = onnx.load(str(source))
    initializer_names = {init.name for init in model.graph.initializer}
    real_inputs = [i for i in model.graph.input if i.name not in initializer_names]
    del model.graph.input[:]
    model.graph.input.extend(real_inputs)
    return model


def replace_nodes(model, nodes) -> None:
    del model.graph.node[:]
    model.graph.node.extend(nodes)


def int8_weights(model) -> None:
    from onnx import helper, numpy_helper

    initializers, dequantize = [], []
    for init in model.graph.initializer:
        weights = numpy_helper.to_array(init)
        if weights.dtype != np.float32 or weights.size < LARGE_TENSOR:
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
    replace_nodes(model, dequantize + list(model.graph.node))


def webgpu_ops(model) -> None:
    """Rewrite the ops onnxruntime's WebGPU backend can't run, without changing the maths."""
    from onnx import helper, numpy_helper, shape_inference

    graph = model.graph
    weights = {init.name: numpy_helper.to_array(init).astype(np.float32) for init in graph.initializer}
    ranks = {vi.name: len(vi.type.tensor_type.shape.dim)
             for vi in [*shape_inference.infer_shapes(model).graph.value_info, *graph.input]}
    nodes, extra, renamed = [], [], {}
    for node in graph.node:
        node.input[:] = [renamed.get(name, name) for name in node.input]
        name = node.name
        if node.op_type == "Dropout":
            renamed[node.output[0]] = node.input[0]
        elif node.op_type == "PRelu":
            x, slope = node.input
            nodes += [
                helper.make_node("Relu", [x], [f"{name}_pos"]),
                helper.make_node("Neg", [x], [f"{name}_negx"]),
                helper.make_node("Relu", [f"{name}_negx"], [f"{name}_neg"]),
                helper.make_node("Mul", [slope, f"{name}_neg"], [f"{name}_scaled"]),
                helper.make_node("Sub", [f"{name}_pos", f"{name}_scaled"], [node.output[0]]),
            ]
        elif node.op_type == "BatchNormalization":
            x, gamma, beta, mean, var = node.input
            eps = next((a.f for a in node.attribute if a.name == "epsilon"), 1e-5)
            scale = weights[gamma] / np.sqrt(weights[var] + eps)
            shift = weights[beta] - weights[mean] * scale
            shape = [-1, 1, 1] if ranks.get(x, 4) == 4 else [-1]
            extra += [numpy_helper.from_array(scale.reshape(shape), f"{name}_scale"),
                      numpy_helper.from_array(shift.reshape(shape), f"{name}_shift")]
            nodes += [helper.make_node("Mul", [x, f"{name}_scale"], [f"{name}_mul"]),
                      helper.make_node("Add", [f"{name}_mul", f"{name}_shift"], [node.output[0]])]
        else:
            nodes.append(node)
    if any(out.name in renamed for out in graph.output):
        sys.exit("SFace's output comes straight from a Dropout; the rewrite doesn't handle that")
    replace_nodes(model, nodes)
    graph.initializer.extend(extra)
    used = {name for node in graph.node for name in node.input}
    keep = [init for init in graph.initializer if init.name in used]
    del graph.initializer[:]
    graph.initializer.extend(keep)
    del graph.value_info[:]


def fp16_weights(model) -> None:
    from onnx import TensorProto, helper, numpy_helper

    casts = []
    for init in list(model.graph.initializer):
        weights = numpy_helper.to_array(init)
        if weights.dtype != np.float32 or weights.size < LARGE_TENSOR:
            continue
        model.graph.initializer.remove(init)
        model.graph.initializer.append(numpy_helper.from_array(weights.astype(np.float16), f"{init.name}_fp16"))
        casts.append(helper.make_node("Cast", [f"{init.name}_fp16"], [init.name], to=TensorProto.FLOAT))
    replace_nodes(model, casts + list(model.graph.node))


def save(model, target: Path) -> None:
    import onnx

    onnx.checker.check_model(model)
    onnx.save(model, str(target))


def check_against(original: Path, built: Path) -> None:
    """Embeddings of the browser model must match the original's on the same input."""
    try:
        import onnxruntime
    except ImportError:
        print(f"  (onnxruntime not installed: skipped the output check for {built.name})")
        return
    face = np.random.default_rng(0).uniform(0, 255, (1, 3, 112, 112)).astype(np.float32)

    def embed(path: Path) -> np.ndarray:
        options = onnxruntime.SessionOptions()
        options.log_severity_level = 3  # the original's inputs quirk logs a warning per weight
        session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        return session.run(None, {session.get_inputs()[0].name: face})[0].ravel()

    a, b = embed(original), embed(built)
    cosine = float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
    if cosine < MIN_COSINE[built.name]:
        sys.exit(f"{built.name}: cosine {cosine:.5f} vs the original is below {MIN_COSINE[built.name]}")
    print(f"  {built.name}: cosine {cosine:.6f} vs the original")


def main() -> None:
    yunet = SOURCE / "face_detection_yunet_2023mar.onnx"
    sface = SOURCE / "face_recognition_sface_2021dec.onnx"
    for path in (yunet, sface):
        if not path.is_file():
            sys.exit(f"missing {path}; run `python download_models.py` first")
    TARGET.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(yunet, TARGET / "yunet_2023mar.onnx")

    cpu = load_sface(sface)
    int8_weights(cpu)
    save(cpu, TARGET / "sface_2021dec_int8w.onnx")

    gpu = load_sface(sface)
    webgpu_ops(gpu)
    fp16_weights(gpu)
    save(gpu, TARGET / "sface_2021dec_fp16w_gpu.onnx")

    for path in sorted(TARGET.glob("*.onnx")):
        print(f"{path.relative_to(ROOT)}  {path.stat().st_size / 1e6:.1f} MB")
    for name in MIN_COSINE:
        check_against(sface, TARGET / name)


if __name__ == "__main__":
    main()
