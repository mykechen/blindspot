# Models

Browser copies of the OpenCV Zoo models, made by `scripts/build_web_models.py`.

| File | From | License |
|---|---|---|
| `yunet_2023mar.onnx` | [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), unchanged | MIT (see the model page) |
| `sface_2021dec_int8w.onnx` | [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface), weights stored as int8 | Apache 2.0 (see the model page) |

The SFace copy computes the same thing as the original: weights are dequantized back to
float32 when the model loads. Embeddings stay within cosine 0.99 of the original.
