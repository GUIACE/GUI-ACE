# GUI-TELL

### Target Explanations through Learned Localization

Turn recorded GUI actions into semantic descriptions with a single screenshot.

[Paper](paper/GUI-TELL.pdf) · [Models & Data](https://huggingface.co/GUI-ACE-Anonymous) · [Inference](tell_inference_example/) · [Judge](tell_judge/) · [Demos](#demos) · [Results](#results) · [TELL-Curator](#tell-curator) · [Evaluation Records](#evaluation-records) · [Evaluation Viewer](#evaluation-viewer) · [Resources](#resources)

**TELL-1.3B and TELL-8B** explain which UI element receives an action and what the action does, using a single screenshot, action parameters, and available previous-step textual context. These descriptions support GUI-agent training data construction and user behavior analysis.

<p align="center">
  <img src="assets/overview.png" width="100%" alt="TELL converts a screenshot, action parameters, and previous-step text into structured action descriptions for training data construction and user behavior analysis.">
</p>

*GUI action explanation with TELL. UI and downstream examples are illustrative.*

## Demos

[Run the real-phone demo with KnowUScreen](KnowUScreen/) — live screen preview, action explanations, and interaction history. See its README for setup and supported-device limitations.

Both videos demonstrate TELL-1.3B running on an NVIDIA GeForce RTX 4070 GPU. Select a preview to open the video.

| Calendar | Meituan |
| --- | --- |
| [![Calendar action explanations.](assets/calendar-demo.jpg)](assets/calendar-demo.mp4) | [![Meituan action explanations.](assets/meituan-demo.jpg)](assets/meituan-demo.mp4) |
| [Watch demo](assets/calendar-demo.mp4) · 1 min 23 sec | [Watch demo](assets/meituan-demo.mp4) · 1 min 35 sec |

## Results

TELL-1.3B and TELL-8B achieve **92.50%** and **94.54%** joint semantic accuracy on 1,666 actions with human-verified reference annotations.

<p align="center">
  <img src="assets/main-results.png" width="100%" alt="Single-image joint semantic accuracy across TELL and the evaluated baselines.">
</p>

*All models above use one screenshot without external region boxes. Point includes clicks and long presses.*

Single-image TELL-8B also outperforms dual-image Qwen3.8-2.4T and Claude Opus 5 in overall joint semantic accuracy. Instructions reconstructed from TELL descriptions improve downstream offline GUI navigation and grounding compared with the original training instructions.

## TELL-Curator

[Annotation pipeline code](TELL-Curator/) for region localization, visual correction, semantic annotation, and quality control.

<p align="center">
  <img src="assets/ace-curator.png" width="100%" alt="TELL-Curator annotation pipeline with region refinement, semantic annotation, and quality control.">
</p>

## Evaluation records

The [evaluation directory](evaluation/) contains the 1,666 reference annotations and the saved predictions and judgments for TELL-1.3B and TELL-8B, together with aggregate results. Join records using `id`. The full image archive and interactive evaluation viewers are not included.

## Evaluation Viewer

### Model evaluation

[Download the offline evaluation viewer (ZIP, 1.86 GiB)](https://huggingface.co/datasets/GUI-ACE-Anonymous/ACE-Dataset/resolve/main/evaluation-viewers/models1666-review.zip?download=true)

Explore **21 model configurations across 1,666 actions**, with screenshots, predictions, and judge explanations.

Extract the entire archive and open `benchmark1666_viewer/index.html` in your browser.

### Human and automated judge comparison

[Download the judge comparison viewer (ZIP, 133 MiB)](https://huggingface.co/datasets/GUI-ACE-Anonymous/ACE-Dataset/resolve/main/evaluation-viewers/audit100-review.zip?download=true)

Compare audit baseline labels and automated judgments for **100 scenes and 300 model responses**.

Extract the entire archive and open `index.html` in your browser. Both viewers work offline and retain the model names used in their releases.

## Resources

- [Paper (PDF)](paper/GUI-TELL.pdf)
- [Supplementary material (PDF)](supplementary.pdf)
- [Supplementary package guide](SUPPLEMENTARY.md)

- [Inference example and setup](tell_inference_example/) — TELL-1.3B and TELL-8B, with five screenshot examples.
- [TELL-Curator annotation pipeline](TELL-Curator/)
- [Judge script and examples](tell_judge/)
- [KnowUScreen real-phone demo system](KnowUScreen/)
- Model weights and full datasets are hosted separately.
- [ACE-1.3B](https://huggingface.co/GUI-ACE-Anonymous/ACE-1.3B)
- [ACE-8B](https://huggingface.co/GUI-ACE-Anonymous/ACE-8B)
- [ACE Dataset](https://huggingface.co/datasets/GUI-ACE-Anonymous/ACE-Dataset)

Existing Hugging Face releases retain their ACE names.

## Citation

```bibtex
@misc{zhang2026guitell,
  title  = {{GUI-TELL}: Explaining Actions from {GUI} Interaction Logs},
  author = {Zhang, Weiming and Yang, Haocheng and Xiao, Disheng and Jin, Haiming and Zhang, Kai and Wang, Yuling and Ying, Kai},
  year   = {2026},
  url    = {https://github.com/GUIACE/GUI-TELL/blob/main/paper/GUI-TELL.pdf}
}
```
