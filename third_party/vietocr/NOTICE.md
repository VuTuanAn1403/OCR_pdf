# VietOCR inference adaptation

`src/ocr_recognition/vietocr_runtime.py` adapts the greedy decoding loop and
width-bucket predictor behavior of VietOCR 0.3.13, distributed under Apache-2.0.
The original license is included in [LICENSE](LICENSE), copied without changes
from the installed, pinned `vietocr-0.3.13.dist-info/LICENSE`.

Upstream: [pbcquoc/vietocr](https://github.com/pbcquoc/vietocr), specifically
`vietocr/tool/translate.py`, `vietocr/tool/predictor.py` and
`vietocr/model/seqmodel/transformer.py`.

The adaptation adds guarded GPU token selection, an optional original-mask
cache, runtime applicability checks, telemetry and rollback. It preserves
the original batch membership, horizon, EOS lifetime and confidence formula.
The original package files and model weights are not modified. Hashes and
source snapshots for the executed experiments are retained with the local
performance evidence; this notice does not claim a new upstream release.
