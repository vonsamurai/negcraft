# Models

Model files are not committed (see `.gitignore`). Fetch them into `assets/models/` (or a folder
named by `$NEGCRAFT_MODELS`) and check the hash.

| File | Used for | Source (official project) | Licence | Size | SHA-256 |
|---|---|---|---|---|---|
| `seeta_fd_frontal_v1.0.bin` | Auto rotate: frontal face detection (`negative::orient`, via the `rustface` crate) | https://github.com/atomashpolskiy/rustface/raw/master/model/seeta_fd_frontal_v1.0.bin (the `rustface` repository's `model/` folder; last changed in commit `ed462d1`, 2017-12-26; fetched at master `fa3d5b5`) | BSD-2-Clause: SeetaFace Detection, © 2016 VIPL group, ICT, Chinese Academy of Sciences, as stated in the repository's `LICENSE` | 1,209,904 bytes | `c4619d066ed35e84d9a8e842860b0dff567aba0cbb139881075538761db3ff5d` |
| `yolox_nano.onnx` | Auto rotate: people at each rotation (`negative::person`, run with the `tract-onnx` crate, MIT OR Apache-2.0) | https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx (the official YOLOX repository's release 0.1.1rc0, its ONNX demo model) | Apache-2.0 (the repository's `LICENSE`) | 3,659,407 bytes | `c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d` |
| `en_PP-OCRv4_mobile_rec.onnx` | Auto flip: edge print read as text (`negative::ocr`, D82) | PaddleOCR's official English PP-OCRv4 mobile recogniser, https://huggingface.co/PaddlePaddle/en_PP-OCRv4_mobile_rec (`inference.json` sha256 `7a2302e0…22f9`, `inference.pdiparams` `75f64a1f…2f56`, `inference.yml` `5f6b19b6…3200`), converted with paddle2onnx 2.1.0 and cleaned by `tools/models/prepare.py` | Apache-2.0 (model card `license: apache-2.0`; PaddleOCR repository `LICENSE`) | 7,655,008 bytes | `f92f9999240b3a660435f83bc1e11f4feab91cd6e5584d8170389e1c1f225925` |
| `PP-OCRv4_mobile_det.onnx` | Auto flip: text boxes in the picture, for words read in it (`negative::ocr::TextDetector`, D84) | PaddleOCR's official PP-OCRv4 mobile text detector, https://huggingface.co/PaddlePaddle/PP-OCRv4_mobile_det (`inference.json` sha256 `05feef1a…0f5c`, `inference.pdiparams` `54a85087…7829`, `inference.yml` `4f5bd0de…77f6`), converted with paddle2onnx 2.1.0 and cleaned by `tools/models/prepare.py` | Apache-2.0 (model card `license: apache-2.0`, checked 2026-10-09; PaddleOCR repository `LICENSE`) | 4,738,128 bytes | `53dd78ecd7fd1888d6cc8e88527fab08a430940a9171c8602727d5f2ad5b468a` |
| `english_words.txt` | Auto flip: the words a picture's text must be to count (`negative::ocr::words`, D84). A word list, not a model | SCOWL 2020.12.07, https://sourceforge.net/projects/wordlist/files/SCOWL/2020.12.07/scowl-2020.12.07.tar.gz/download (tar sha256 `5587667caa20c4891390c2d42dbb4d5c4c3f41bee77af1457ece3ba23fb859cc`): English and American levels 10–60, accents dropped, alphabetic, 3+ letters, upper case, built by `tools/models/prepare.py` | SCOWL's permissive notice (the archive's `Copyright`: use, copy, modify, distribute and sell for any purpose, keeping the notice; its sources are public domain or under like notices; the full notice is kept beside the list as `english_words.COPYRIGHT`, sha256 `283326a422e29c510e2ba6805518c418ce3c35ed1fadc3eec83d2da4f6c5a055`, written by `tools/models/prepare.py` and committed). Not MIT/Apache by name: a permissive notice of the same kind, accepted for this data asset (parent, 2026-10-09) | 77,161 words, 734,075 bytes | `2d03ad66685a293d524c3f858d50f229a5c4b4da34091fbe608ef4a467325967` |
| `face_detection_yunet_2023mar.onnx` | Auto rotate: faces with landmarks, up from eyes over mouth (`negative::upright`, D83) | https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx (the OpenCV model zoo, as published) | MIT (`models/face_detection_yunet/LICENSE`, © 2020 Shiqi Yu) | 232,589 bytes | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| `rtmpose-t_body7_256x192.onnx` | Auto rotate: body keypoints in the people YOLOX finds, up from head over hips (`negative::upright`, D83) | MMPose's official ONNX release https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-t_simcc-body7_pt-body7_420e-256x192-026a1439_20230504.zip (zip sha256 `937003a70832d9cc34ea16927f504792f3133e92dda1b9c626236bbbe9e805cb`), `end2end.onnx` cleaned by `tools/models/prepare.py` | Apache-2.0 (MMPose repository `LICENSE`). Trained on the Body7 mix of public pose datasets; the weights are released under the repository's licence | 13,345,094 bytes | `eeb6e8b0e68e1642b85c4c5c01fa3a1d5ebb5d21f1040227d03d71e6ef2104b2` |

```bash
mkdir -p assets/models
curl -L -o assets/models/seeta_fd_frontal_v1.0.bin https://github.com/atomashpolskiy/rustface/raw/master/model/seeta_fd_frontal_v1.0.bin
shasum -a 256 assets/models/seeta_fd_frontal_v1.0.bin
```

```bash
curl -L -o assets/models/yolox_nano.onnx https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx
shasum -a 256 assets/models/yolox_nano.onnx
```

```bash
# YuNet, as published
curl -L -o assets/models/face_detection_yunet_2023mar.onnx https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
# PP-OCRv4 English recogniser and RTMPose-t: fetch, then convert/clean (paddlepaddle, paddle2onnx, onnx)
mkdir -p dl/en_PP-OCRv4_mobile_rec
for f in inference.json inference.pdiparams inference.yml; do curl -L -o dl/en_PP-OCRv4_mobile_rec/$f https://huggingface.co/PaddlePaddle/en_PP-OCRv4_mobile_rec/resolve/main/$f; done
curl -L -o dl/rtmpose-t_body7.zip https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-t_simcc-body7_pt-body7_420e-256x192-026a1439_20230504.zip
python tools/models/prepare.py dl assets/models
shasum -a 256 assets/models/*.onnx
```

If a model is missing, auto rotate does without it. Without the face model only the scene cue
is left, and it is never applied on its own. Without the person model, frames without a confident
face are left as they are. Frames left as they are are flagged `orientation_uncertain`.

Without the text model auto flip reads glyph shapes only (D59/D73). Without the text detector
or the word list no words are read in the picture (D84). Without YuNet or RTMPose
the up cue (D83) uses the other one, and without both auto rotate falls back to the cues above.

## Rejected

- **RTMO-s (one-stage pose, MMPose ONNX release):** its exported post-processing (TopK on a
  data-dependent count) does not run in tract, and its keypoints are decoded after NMS by a learned
  head, so the graph cannot be cut before it. RTMPose-t on YOLOX's people does the same job.
- **Apple Vision (macOS):** used only as a development cross-check (O11/O12); not pure Rust, never
  a dependency of `negative`.

- **OCR for auto flip: `ocrs` + `rten`.** The code is pure Rust and MIT/Apache-2.0, but the models
  (https://huggingface.co/robertknight/ocrs) are licensed CC-BY-SA-4.0, which is not a permissive
  licence. They are trained on HierText, which is also CC-BY-SA-4.0. Auto flip instead uses its
  own stroke-letter handedness matcher (`negative::edgeprint`), which needs no model.
- **OCR or face models that need a C++ runtime** (OpenCV, ONNX Runtime): not pure Rust.
