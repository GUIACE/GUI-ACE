<h1 align="center">GUI-TELL</h1>
<h3 align="center">Explaining Actions from GUI Interaction Logs</h3>

<p align="center">
  Turn recorded GUI actions into semantic descriptions with a single screenshot.
</p>

<p align="center">
  <a href="paper/GUI-TELL.pdf">Paper</a> ·
  <a href="https://huggingface.co/GUI-ACE-Anonymous">Models &amp; Data</a> ·
  <a href="ace_inference_example/">Inference</a> ·
  <a href="ace_judge/">Judge</a> ·
  <a href="#demos">Demos</a> ·
  <a href="#results">Results</a> ·
  <a href="#tell-curator">TELL-Curator</a> ·
  <a href="#evaluation-viewer">Evaluation Viewer</a> ·
  <a href="#resources">Resources</a>
</p>

**GUI-TELL (Target Explanations through Learned Localization)** explains which UI element receives an action and what the action does, using a single screenshot, action parameters, and available previous-step text. Its 1.3B and 8B models provide descriptions for GUI-agent training and user behavior analysis.

*Previously GUI-ACE. Existing code paths, released assets, and model links retain their ACE names.*

<p align="center">
  <img src="assets/overview.png" width="100%" alt="TELL converts a screenshot, action parameters, and previous-step text into structured action descriptions for training data construction and user behavior analysis.">
</p>

*GUI action explanation with TELL. UI and downstream examples are illustrative.*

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

TELL-1.3B and TELL-8B achieve **92.50%** and **94.54%** joint semantic accuracy on 1,666 actions with human-verified reference annotations.

<p align="center">
  <img src="assets/main-results.png" width="100%" alt="Single-image joint semantic accuracy across TELL and the evaluated baselines.">
</p>

*All models above use one screenshot without external region boxes. Point includes clicks and long presses.*

See the [paper](paper/GUI-TELL.pdf) for comparisons, ablations, and downstream GUI navigation and grounding results.

## TELL-Curator

[Annotation pipeline code](ACE-curator/) for region localization, visual correction, semantic annotation, and quality control.

<p align="center">
  <img src="assets/ace-curator.png" width="100%" alt="TELL-Curator annotation pipeline with region refinement, semantic annotation, and quality control.">
</p>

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
- [Inference example and setup](ace_inference_example/) — ACE-1.3B and ACE-8B, with five screenshot examples.
- [TELL-Curator annotation pipeline](ACE-curator/)
- [Judge script and examples](ace_judge/)
- [KnowUScreen real-phone demo system](KnowUScreen/)
- [ACE-1.3B](https://huggingface.co/GUI-ACE-Anonymous/ACE-1.3B)
- [ACE-8B](https://huggingface.co/GUI-ACE-Anonymous/ACE-8B)
- [ACE Dataset](https://huggingface.co/datasets/GUI-ACE-Anonymous/ACE-Dataset)

## Citation

```bibtex
@misc{zhang2026guitell,
  title  = {{GUI-TELL}: Explaining Actions from {GUI} Interaction Logs},
  author = {Zhang, Weiming and Yang, Haocheng and Xiao, Disheng and Jin, Haiming and Zhang, Kai and Wang, Yuling and Ying, Kai},
  year   = {2026},
  url    = {https://github.com/GUIACE/GUI-TELL/blob/main/paper/GUI-TELL.pdf}
}
```
