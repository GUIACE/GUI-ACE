<h1 align="center">GUI-ACE</h1>
<h3 align="center">Action-Conditioned Explanation of GUI Interactions</h3>

<p align="center">
  Turn recorded GUI actions into semantic descriptions with a single screenshot.
</p>

<p align="center">
  <a href="https://huggingface.co/GUI-ACE-Anonymous">Models &amp; Data</a> ·
  <a href="ace_inference_example/">Inference</a> ·
  <a href="ace_judge/">Judge</a> ·
  <a href="#demos">Demos</a> ·
  <a href="#results">Results</a> ·
  <a href="#ace-curator">ACE-Curator</a> ·
  <a href="#evaluation-viewer">Evaluation Viewer</a> ·
  <a href="#resources">Resources</a>
</p>

**ACE-1.3B and ACE-8B** explain which UI element receives an action and what the action does, using a single screenshot, action parameters, and available previous-step textual context. These descriptions support GUI-agent training data construction and user behavior analysis.

<p align="center">
  <img src="assets/overview.png" width="100%" alt="ACE converts a screenshot, action parameters, and previous-step text into structured action descriptions for training data construction and user behavior analysis.">
</p>

*GUI action explanation with ACE. UI and downstream examples are illustrative.*

## Demos

[Run the real-phone demo with KnowUScreen](KnowUScreen/) — live screen preview, action explanations, and interaction history. See its README for setup and supported-device limitations.

Both videos demonstrate ACE-1.3B running on an NVIDIA GeForce RTX 4070 GPU. Select a preview to open the video.

<table>
  <tr>
    <th width="50%">Calendar</th>
    <th width="50%">Meituan</th>
  </tr>
  <tr>
    <td><a href="assets/calendar-demo.mp4"><img src="assets/calendar-demo.jpg" width="100%" alt="Calendar action explanations."></a></td>
    <td><a href="assets/meituan-demo.mp4"><img src="assets/meituan-demo.jpg" width="100%" alt="Meituan action explanations."></a></td>
  </tr>
  <tr>
    <td align="center"><a href="assets/calendar-demo.mp4">Watch demo</a> · 1 min 23 sec</td>
    <td align="center"><a href="assets/meituan-demo.mp4">Watch demo</a> · 1 min 35 sec</td>
  </tr>
</table>

## Results

ACE-1.3B and ACE-8B achieve **92.50%** and **94.54%** joint semantic accuracy on 1,666 actions with human-verified reference annotations.

<p align="center">
  <img src="assets/main-results.png" width="100%" alt="Single-image joint semantic accuracy across ACE and the evaluated baselines.">
</p>

*All models above use one screenshot without external region boxes. Point includes clicks and long presses.*

Single-image ACE-8B also outperforms dual-image Qwen3.8-2.4T and Claude Opus 5 in overall joint semantic accuracy. Instructions reconstructed from ACE descriptions improve downstream offline GUI navigation and grounding compared with the original training instructions.

## ACE-Curator

[Annotation pipeline code](ACE-curator/) for region localization, visual correction, semantic annotation, and quality control.

<p align="center">
  <img src="assets/ace-curator.png" width="100%" alt="ACE-Curator annotation pipeline with region refinement, screen and action descriptions, rule-based validation, reverse grounding, and two-pass verification.">
</p>

## Evaluation Viewer

### Model evaluation

[Download the offline evaluation viewer (ZIP, 1.86 GiB)](https://huggingface.co/datasets/GUI-ACE-Anonymous/ACE-Dataset-Assets/resolve/main/evaluation-viewers/models1666-review.zip?download=true)

Explore **21 model configurations across 1,666 actions**, including screenshots, reference annotations, predictions, and judge explanations.

Extract the entire archive and open `benchmark1666_viewer/index.html` in your browser. Keep `index.html`, `data/`, and `images/` together. No server or internet connection is required after downloading.

### Human and automated judge comparison

[Download the judge comparison viewer (ZIP, 133 MiB)](https://huggingface.co/datasets/GUI-ACE-Anonymous/ACE-Dataset-Assets/resolve/main/evaluation-viewers/audit100-review.zip?download=true)

Compare audit baseline labels and automated judgments for **100 scenes and 300 model responses**, alongside screenshots, reference answers, predictions, and judge explanations. The viewer includes the description of how its Human Judge baseline labels were obtained.

Extract the entire archive and open `index.html` in your browser. Keep `index.html` and `images/` together. No server or internet connection is required after downloading.

## Resources

- [Inference example and setup](ace_inference_example/) — ACE-1.3B and ACE-8B, with five screenshot examples.
- [ACE-Curator annotation pipeline](ACE-curator/)
- [Judge script and examples](ace_judge/)
- [KnowUScreen real-phone demo system](KnowUScreen/)
- [ACE-1.3B](https://huggingface.co/GUI-ACE-Anonymous/ACE-1.3B)
- [ACE-8B](https://huggingface.co/GUI-ACE-Anonymous/ACE-8B)
- [ACE Dataset Assets](https://huggingface.co/datasets/GUI-ACE-Anonymous/ACE-Dataset-Assets)
