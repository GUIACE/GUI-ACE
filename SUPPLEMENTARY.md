# GUI-TELL Supplementary Materials

This package contains the paper appendix, annotation and inference code, evaluation records, and phone demonstrations.

## Contents

| Path | Contents |
| --- | --- |
| [supplementary.pdf](supplementary.pdf) | Paper appendix |
| [TELL-Curator/](TELL-Curator/) | Localization, semantic annotation, reverse grounding, and quality filtering |
| [tell_inference_example/](tell_inference_example/) | Model inference code, examples, and screenshots |
| [tell_judge/](tell_judge/) | Semantic evaluation code and examples |
| [KnowUScreen/](KnowUScreen/) | Real-phone demonstration system |
| [assets/](assets/) | Calendar and Meituan videos and preview images |
| [evaluation/benchmark1666.jsonl](evaluation/benchmark1666.jsonl) | 1,666 reference annotations with bounding boxes |
| [evaluation/TELL-1.3B/](evaluation/TELL-1.3B/) and [evaluation/TELL-8B/](evaluation/TELL-8B/) | Model predictions and evaluation records |
| [evaluation/summary.json](evaluation/summary.json) | Aggregate results |

## Running the code

Install the dependencies for the relevant module, then configure its model weights or API services.

- **Model inference:** Follow [tell_inference_example/README.md](tell_inference_example/README.md) to set the local checkpoint, model class, and input mode, then run `inference.py`.
- **Annotation:** Configure the annotation, verification, and reverse-grounding models, then run `TELL-Curator/run.py`. Input fields are defined in that directory's `scripts/00_prepare_inputs.py`.
- **Semantic evaluation:** Prepare inputs following `tell_judge/examples.jsonl`, configure the text judge and the two visual-review models, then run `judge.py`.
- **Phone demonstration:** Follow [KnowUScreen/README.md](KnowUScreen/README.md) to deploy the model service and phone bridge.

Supply your own model weights. Place the full evaluation screenshots under `evaluation/benchmark_images/images/`; image paths in the evaluation records are relative to `evaluation/`. Convert the exported evaluation records to the relevant example input schema before passing them to the scripts.

## Evaluation records

The results use single-image input and five-field output. Join reference annotations, predictions, and judgments using `id`.

| Model | Correct samples | Joint semantic accuracy |
| --- | ---: | ---: |
| TELL-1.3B | 1,541 / 1,666 | 92.50% |
| TELL-8B | 1,575 / 1,666 | 94.54% |

Prediction files contain parsed five-field outputs. Judgment files contain verdicts, reasons, and text/visual review records. A Point or Swipe response is correct when both the target and joint-semantic checks pass; TYPE uses the joint-semantic verdict.

Single-image inference uses the pre-action screenshot for Point and Swipe, and the post-action screenshot for TYPE. The two-image questions in the reference file are for annotation; use the inference example protocol for single-image inference.

`[URL_REDACTED]` denotes an anonymized URL.
