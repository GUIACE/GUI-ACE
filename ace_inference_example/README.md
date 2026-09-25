# ACE Inference

Requires Linux, an NVIDIA CUDA GPU, and a complete merged ACE checkpoint.

Tested with Python 3.10.20, PyTorch 2.6.0+cu124, torchvision 0.21.0+cu124, Transformers 5.8.0, and Pillow 12.2.0.

```bash
python -m pip install -r requirements.txt
python inference.py --architecture ace-1.3b --model ./ACE-1.3B
python inference.py --architecture ace-8b --model ./ACE-8B
```

Edit `examples.json` to supply images and requests. Image paths are relative to that file. TYPE uses the screenshot after typing. Coordinates are normalized to 0-1000, with the origin at the top left.

ACE-1.3B uses 16x mode. Results are printed as JSONL to standard output.
