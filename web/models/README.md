# Models

Browser copies of the OpenCV Zoo models, made by `scripts/build_web_models.py`.

| File | From | Used by | License |
|---|---|---|---|
| `yunet_2023mar.onnx` | [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), unchanged | both backends | MIT (see the model page) |
| `sface_2021dec_int8w.onnx` | [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface), weights stored as int8 | CPU (WebAssembly) | Apache 2.0 (see the model page) |
| `sface_2021dec_fp16w_gpu.onnx` | SFace, ops rewritten for WebGPU, weights stored as float16 | WebGPU | Apache 2.0 (see the model page) |

Both SFace copies compute the same thing as the original. The int8 copy dequantizes its
weights back to float32 when it loads (embeddings within cosine 0.99 of the original).
The WebGPU copy replaces PRelu, BatchNormalization and Dropout with equivalent basic ops,
which onnxruntime's WebGPU backend can run (cosine 0.99999 of the original).
