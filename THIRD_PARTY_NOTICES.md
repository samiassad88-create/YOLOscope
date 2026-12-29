# Third-party software

YOLOscope ships these libraries unchanged, each under its own licence:

| File | Library | Version | Licence |
|---|---|---|---|
| `three.js` (and inside `offline.js`) | three.js | 0.160.0 | MIT, Copyright © 2010-2023 three.js authors |
| `ort.js`, `ort-glue.js`, `ort.wasm` (and inside `offline.js`) | ONNX Runtime Web | 1.22.0 | MIT, Copyright © Microsoft Corporation |
| `katex.js`, `katex.css`, `fonts/` | KaTeX | 0.19.4 | MIT, Copyright © 2013-2020 Khan Academy and other contributors; fonts under the SIL Open Font License 1.1 |

The baseline network structures follow the model files of Ultralytics (https://github.com/ultralytics/ultralytics), which is licensed under AGPL-3.0. The Python helper and the training pack use Ultralytics and PyTorch, which you install yourself.

The practice model in `practice-model.js` was trained with Ultralytics on drawn practice boards made by YOLOscope; it is for learning the screens only.

The full licence texts are in [`licenses/`](licenses/).
