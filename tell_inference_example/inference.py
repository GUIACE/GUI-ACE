import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--input-mode', choices=['16x', 'standard'], required=True)
    parser.add_argument('--model-class', required=True, help='Compatible class exported by transformers')
    parser.add_argument('--examples', type=Path, default=Path(__file__).with_name('examples.json'))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--max-new-tokens', type=int, default=768)
    args = parser.parse_args()

    import torch
    from PIL import Image, ImageOps
    import transformers
    from transformers import AutoProcessor
    model_class = getattr(transformers, args.model_class)

    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('A CUDA device is required.')
    torch.cuda.set_device(device)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    use_16x = args.input_mode == '16x'
    if use_16x:
        processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
        model = model_class.from_pretrained(
            args.model, dtype=dtype, trust_remote_code=True
        ).to(device).eval()
    else:
        processor = AutoProcessor.from_pretrained(
            args.model, min_pixels=16 * 28 * 28, max_pixels=1280 * 28 * 28
        )
        model = model_class.from_pretrained(
            args.model, dtype=dtype, attn_implementation='sdpa'
        ).to(device).eval()

    examples = json.loads(args.examples.read_text(encoding='utf-8'))
    with torch.inference_mode():
        for example in examples:
            with Image.open(args.examples.parent / example['image']) as source:
                image = ImageOps.exif_transpose(source).convert('RGB')
            try:
                messages = [{'role': 'user', 'content': [
                    {'type': 'image', 'image': image},
                    {'type': 'text', 'text': json.dumps(example['input'], ensure_ascii=False, separators=(',', ':'))},
                ]}]
                if use_16x:
                    inputs = processor.apply_chat_template(
                        [messages], add_generation_prompt=True, tokenize=True,
                        return_dict=True, return_tensors='pt', enable_thinking=False,
                        processor_kwargs={'downsample_mode': '16x', 'padding': True},
                    )
                else:
                    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                    inputs = processor(text=[text], images=[image], padding=True, return_tensors='pt')
                inputs = {
                    key: value.to(device=device, dtype=dtype if value.is_floating_point() else value.dtype)
                    if isinstance(value, torch.Tensor) else value
                    for key, value in inputs.items()
                }
                generated = model.generate(
                    **inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                    use_cache=True, **({'downsample_mode': '16x'} if use_16x else {}),
                )
                output = processor.decode(
                    generated[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True
                ).strip()
                try:
                    output = json.loads(output)
                except json.JSONDecodeError:
                    pass
                print(json.dumps({'image': example['image'], 'output': output}, ensure_ascii=False), flush=True)
            finally:
                image.close()


if __name__ == '__main__':
    main()
