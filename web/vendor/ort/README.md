# onnxruntime-web 1.23.2

Vendored from the npm package `onnxruntime-web@1.23.2` (`dist/`), so the app has no
build step and loads nothing from third-party servers. Copyright (c) Microsoft
Corporation, MIT License: https://github.com/microsoft/onnxruntime/blob/main/LICENSE

Two builds, and a browser downloads only one of them (see `web/js/engine.js`):

- WebGPU (used when the browser has WebGPU): `ort.webgpu.min.mjs`,
  `ort-wasm-simd-threaded.asyncify.mjs`, `ort-wasm-simd-threaded.asyncify.wasm` (25.5 MB).
- WebAssembly / CPU (the fallback): `ort.wasm.min.mjs`, `ort-wasm-simd-threaded.mjs`,
  `ort-wasm-simd-threaded.wasm` (11.9 MB).
