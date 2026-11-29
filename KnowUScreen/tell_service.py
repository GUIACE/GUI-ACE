# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import base64
import gc
import io
import json
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import requests

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from peft import PeftModel
from PIL import Image
from pydantic import BaseModel, Field, model_validator
from transformers import AutoModelForImageTextToText, AutoProcessor


MODEL_ID = os.getenv("TELL_MODEL_ID", "TELL")
MODEL_ROOT = Path(os.getenv("TELL_MODEL_ROOT", Path(__file__).parent / "models"))
LOCAL_MODEL_DIR = MODEL_ROOT / "TELL"
ADAPTER_ROOT = Path(os.getenv("TELL_ADAPTER_ROOT", Path(__file__).parent / "adapters"))
REQUEST_LOG_PATH = os.getenv("TELL_REQUEST_LOG", "").strip()


class GenerateRequest(BaseModel):
    prompt: str = Field(default="Describe this image.")
    image: str | None = Field(
        default=None,
        description="Single image path, URL, base64 string, or data:image/...;base64 payload.",
    )
    images: list[str] | None = Field(
        default=None,
        description="One or more image paths, URLs, base64 strings, or data URIs.",
    )
    downsample_mode: Literal["16x", "4x"] = Field(
        default="16x",
        description="16x is faster and default; 4x keeps more visual tokens for detail-heavy tasks.",
    )
    enable_thinking: bool = Field(default=False)
    max_new_tokens: int = Field(default=256, ge=1, le=4096)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    debug: dict[str, Any] | None = Field(
        default=None,
        description="Optional client-side diagnostics. Images are intentionally logged separately from this field.",
    )

    @model_validator(mode="after")
    def require_image_input(self) -> "GenerateRequest":
        if self.image and self.images:
            raise ValueError("Use either image or images, not both.")
        if not self.image and not self.images:
            raise ValueError("One of image or images is required.")
        if self.images is not None and len(self.images) == 0:
            raise ValueError("images must contain at least one image.")
        return self


class GenerateResponse(BaseModel):
    model: str
    source: str
    adapter: str | None = None
    prompt: str
    response: str
    image_count: int
    downsample_mode: str
    enable_thinking: bool
    elapsed_sec: float
    vision_encoder_ms: float
    llm_ms: float


class ChatCompletionRequest(BaseModel):
    model: str = Field(default=MODEL_ID)
    messages: list[dict[str, Any]]
    stream: bool = Field(default=False)
    max_tokens: int | None = Field(default=None, ge=1)
    max_new_tokens: int | None = Field(default=None, ge=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    downsample_mode: Literal["16x", "4x"] | None = None
    enable_thinking: bool = Field(default=False)


@dataclass
class LoadedModel:
    processor: object
    model: object
    dtype: torch.dtype


def mps_available() -> bool:
    return bool(
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    )


def resolve_device() -> str:
    requested = os.getenv("TELL_DEVICE", "auto").lower()
    if requested != "auto":
        if requested not in {"cuda", "mps", "cpu"}:
            raise RuntimeError("Unsupported TELL_DEVICE; use auto, cuda, mps, or cpu.")
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("TELL_DEVICE=cuda requested, but CUDA is not available.")
        if requested == "mps" and not mps_available():
            raise RuntimeError("TELL_DEVICE=mps requested, but MPS is not available.")
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if mps_available():
        return "mps"
    return "cpu"


def resolve_dtype(device: str) -> torch.dtype:
    requested = os.getenv("TELL_DTYPE", "auto").lower()
    if requested == "auto":
        if device == "cuda" and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        if device in {"cuda", "mps"}:
            return torch.float16
        return torch.float32
    choices = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    if requested not in choices:
        raise RuntimeError(
            f"Unsupported TELL_DTYPE={requested!r}; use auto, bf16, fp16, or fp32."
        )
    return choices[requested]


def model_source() -> str:
    explicit = os.getenv("TELL_MODEL_PATH", "").strip()
    path = Path(explicit).expanduser() if explicit else LOCAL_MODEL_DIR
    if not path.is_dir():
        raise RuntimeError(
            f"TELL checkpoint directory not found: {path}. Set TELL_MODEL_PATH to your local TELL checkpoint."
        )
    return str(path)


def adapter_source() -> str | None:
    value = os.getenv("TELL_ADAPTER_DIR", "").strip()
    if not value:
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ADAPTER_ROOT / path
    if not path.exists():
        raise RuntimeError(f"TELL_ADAPTER_DIR does not exist: {path}")
    return str(path)


def load_image(value: str) -> Image.Image:
    if value.startswith("http://") or value.startswith("https://"):
        response = requests.get(value, timeout=30)
        response.raise_for_status()
        return Image.open(io.BytesIO(response.content)).convert("RGB")

    if value.startswith("data:image/"):
        _, encoded = value.split(",", 1)
        return Image.open(io.BytesIO(base64.b64decode(encoded))).convert("RGB")

    path = Path(value).expanduser()
    if path.exists():
        return Image.open(path).convert("RGB")

    try:
        return Image.open(io.BytesIO(base64.b64decode(value))).convert("RGB")
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail="image must be an existing path, URL, base64 string, or data URI",
        ) from exc


def clean_generation(text: str) -> str:
    for marker in ("<|im_end|>", "<|endoftext|>"):
        if marker in text:
            text = text.split(marker, 1)[0]
    return text.strip()


def describe_image_input(request: GenerateRequest) -> dict[str, Any]:
    values = request.images if request.images is not None else [request.image]
    items = []
    for value in values:
        if value is None:
            continue
        if value.startswith("data:image/"):
            items.append({"kind": "data_uri", "chars": len(value)})
        elif value.startswith("http://") or value.startswith("https://"):
            items.append({"kind": "url", "value": value})
        elif Path(value).expanduser().exists():
            items.append({"kind": "path", "value": value})
        else:
            items.append({"kind": "base64_or_unknown", "chars": len(value)})
    return {"count": len(items), "items": items}


def write_generate_log(
    request: GenerateRequest,
    response: GenerateResponse,
    client_host: str | None,
) -> None:
    if not REQUEST_LOG_PATH:
        return
    log_path = Path(REQUEST_LOG_PATH).expanduser()
    record = {
        "time": datetime.now(timezone.utc).isoformat(),
        "client_host": client_host,
        "prompt": request.prompt,
        "response": response.response,
        "debug": request.debug,
        "image_input": describe_image_input(request),
        "downsample_mode": request.downsample_mode,
        "enable_thinking": request.enable_thinking,
        "max_new_tokens": request.max_new_tokens,
        "temperature": request.temperature,
        "top_p": request.top_p,
        "adapter": response.adapter,
        "elapsed_sec": response.elapsed_sec,
        "vision_encoder_ms": response.vision_encoder_ms,
        "llm_ms": response.llm_ms,
    }
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as exc:
        print(f"[generate-log] failed to write {REQUEST_LOG_PATH}: {exc}", flush=True)


def cors_origins() -> list[str]:
    defaults = [
        "http://localhost:8020",
        "http://127.0.0.1:8020",
    ]
    extra = [
        item.strip()
        for item in os.getenv("TELL_CORS_ORIGINS", "").split(",")
        if item.strip()
    ]
    return defaults + extra


def _message_text_and_images(message: dict[str, Any]) -> tuple[str, list[str]]:
    content = message.get("content")
    images: list[str] = []
    if isinstance(content, str):
        return content, images
    if not isinstance(content, list):
        return "", images

    text_parts: list[str] = []
    for part in content:
        if not isinstance(part, dict):
            continue
        part_type = part.get("type")
        if part_type == "text":
            text = part.get("text")
            if text:
                text_parts.append(str(text))
        elif part_type == "image_url":
            image_url = part.get("image_url")
            if isinstance(image_url, dict):
                url = image_url.get("url")
            else:
                url = image_url
            if url:
                images.append(str(url))
        elif part_type == "image":
            image = part.get("image")
            if image:
                images.append(str(image))
    return "\n".join(text_parts), images


def chat_request_to_generate(request: ChatCompletionRequest) -> GenerateRequest:
    if request.stream:
        raise HTTPException(
            status_code=400,
            detail="Streaming chat completions are not supported by this local service. Use --no-stream.",
        )

    transcript: list[str] = []
    images: list[str] = []
    for message in request.messages:
        role = str(message.get("role", "user")).strip() or "user"
        text, message_images = _message_text_and_images(message)
        if text:
            transcript.append(f"{role.upper()}:\n{text}")
        images.extend(message_images)

    if not images:
        raise HTTPException(
            status_code=400,
            detail="OpenAI-compatible TELL chat requires at least one image_url/image part.",
        )

    max_new_tokens = request.max_new_tokens or request.max_tokens or 256
    max_new_tokens = max(1, min(int(max_new_tokens), 4096))
    downsample_mode = request.downsample_mode or os.getenv("TELL_DOWNSAMPLE_MODE", "16x")
    if downsample_mode not in {"16x", "4x"}:
        downsample_mode = "16x"

    return GenerateRequest(
        prompt="\n\n".join(transcript).strip(),
        images=images,
        downsample_mode=downsample_mode,
        enable_thinking=request.enable_thinking,
        max_new_tokens=max_new_tokens,
        temperature=request.temperature,
        top_p=request.top_p,
    )


class TELLRuntime:
    def __init__(self) -> None:
        self._generation_lock = threading.Lock()
        self.device = resolve_device()
        self.dtype = resolve_dtype(self.device)
        self._loaded: LoadedModel | None = None
        self._source: str | None = None
        self._adapter: str | None = None

    def _synchronize(self) -> None:
        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        elif self.device == "mps" and mps_available() and hasattr(torch, "mps"):
            torch.mps.synchronize()

    def _empty_cache_if_needed(self) -> None:
        if os.getenv("TELL_EMPTY_CACHE_EACH_REQUEST", "0") == "0":
            return
        gc.collect()
        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif self.device == "mps" and mps_available() and hasattr(torch, "mps"):
            torch.mps.empty_cache()

    def _load_to_device(self, source: str, adapter: str | None) -> LoadedModel:
        processor = AutoProcessor.from_pretrained(source, trust_remote_code=True)
        model = AutoModelForImageTextToText.from_pretrained(
            source,
            dtype=self.dtype,
            device_map="auto" if self.device == "cuda" else None,
            trust_remote_code=True,
        )
        if adapter is not None:
            model = PeftModel.from_pretrained(model, adapter)
        if self.device != "cuda":
            model = model.to(self.device)
        model.eval()
        return LoadedModel(processor=processor, model=model, dtype=self.dtype)

    def _fallback_to_cpu(self, exc: BaseException) -> None:
        print(
            "[runtime] MPS failed; falling back to CPU + float32. "
            f"Generation will be much slower. Error: {exc}",
            flush=True,
        )
        self.device = "cpu"
        self.dtype = torch.float32
        self._loaded = None

    def get(self) -> LoadedModel:
        source = model_source()
        adapter = adapter_source()
        if self._loaded is None or self._source != source or self._adapter != adapter:
            try:
                self._loaded = self._load_to_device(source, adapter)
            except Exception as exc:
                if self.device == "mps":
                    self._fallback_to_cpu(exc)
                    self._loaded = self._load_to_device(source, adapter)
                else:
                    raise
            self._source = source
            self._adapter = adapter
        return self._loaded

    def _model_device_and_dtype(self, model: object) -> tuple[torch.device | str, torch.dtype]:
        return (
            getattr(model, "device", torch.device(self.device)),
            getattr(model, "dtype", self.dtype),
        )

    def generate(self, request: GenerateRequest) -> GenerateResponse:
        # Loading and Triton kernel initialization share mutable state across
        # both HTTP endpoints; concurrent calls must use one model at a time.
        with self._generation_lock:
            return self._generate(request)

    @torch.inference_mode()
    def _generate(self, request: GenerateRequest) -> GenerateResponse:
        started = time.perf_counter()
        loaded = self.get()
        processor = loaded.processor
        model = loaded.model

        image_values = request.images if request.images is not None else [request.image]
        image_start = time.perf_counter()
        pil_images = [load_image(value) for value in image_values if value is not None]
        image_end = time.perf_counter()
        self._synchronize()
        vision_start = time.perf_counter()

        content = [{"type": "image", "image": image} for image in pil_images]
        content.append({"type": "text", "text": request.prompt})
        messages = [{"role": "user", "content": content}]

        model_device, model_dtype = self._model_device_and_dtype(model)
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=request.enable_thinking,
            processor_kwargs={"downsample_mode": request.downsample_mode},
        ).to(model_device, dtype=model_dtype)
        self._synchronize()
        vision_ms = (time.perf_counter() - vision_start) * 1000
        self._synchronize()
        llm_start = time.perf_counter()

        generation_kwargs = {
            "max_new_tokens": request.max_new_tokens,
            "downsample_mode": request.downsample_mode,
            "do_sample": request.temperature > 0,
            "use_cache": True,
        }
        if request.temperature > 0:
            generation_kwargs["temperature"] = request.temperature
        if request.top_p is not None:
            generation_kwargs["top_p"] = request.top_p

        try:
            output = model.generate(**inputs, **generation_kwargs)
        except Exception as exc:
            if self.device == "mps":
                self._fallback_to_cpu(exc)
                return self._generate(request)
            raise
        input_len = inputs["input_ids"].shape[1]
        text = processor.decode(output[0, input_len:], skip_special_tokens=True)
        self._synchronize()
        llm_ms = (time.perf_counter() - llm_start) * 1000
        elapsed_sec = (time.perf_counter() - started) * 1000
        vision_encoder_ms = (vision_ms + (image_end - image_start) * 1000)
        cleaned_text = clean_generation(text)
        image_count = len(pil_images)

        del output
        del inputs
        del pil_images
        self._empty_cache_if_needed()

        return GenerateResponse(
            model=MODEL_ID,
            source=model_source(),
            adapter=adapter_source(),
            prompt=request.prompt,
            response=cleaned_text,
            image_count=image_count,
            downsample_mode=request.downsample_mode,
            enable_thinking=request.enable_thinking,
            elapsed_sec=round(elapsed_sec / 1000, 3),
            vision_encoder_ms=round(vision_encoder_ms, 3),
            llm_ms=round(llm_ms, 3),
        )


app = FastAPI(title="TELL Model Service", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins(),
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)
runtime = TELLRuntime()


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "device": runtime.device,
        "dtype": str(runtime.dtype).replace("torch.", ""),
        "loaded": runtime._loaded is not None,
        "model": MODEL_ID,
        "source": model_source(),
        "adapter": adapter_source(),
    }


@app.get("/model")
def model_info() -> dict[str, object]:
    return {
        "model": MODEL_ID,
        "configured_model_path": os.getenv("TELL_MODEL_PATH", "").strip() or None,
        "local_path": str(LOCAL_MODEL_DIR),
        "source": model_source(),
        "adapter": adapter_source(),
        "supported_downsample_modes": ["16x", "4x"],
        "supports_multi_image": True,
        "supports_thinking": True,
    }


@app.post("/generate", response_model=GenerateResponse)
def generate(payload: GenerateRequest, http_request: Request) -> GenerateResponse:
    response = runtime.generate(payload)
    client_host = http_request.client.host if http_request.client else None
    write_generate_log(payload, response, client_host)
    return response


@app.get("/v1/models")
def openai_models() -> dict[str, object]:
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_ID,
                "object": "model",
                "created": 0,
                "owned_by": "local",
            }
        ],
    }


@app.post("/v1/chat/completions")
def openai_chat_completions(request: ChatCompletionRequest) -> dict[str, object]:
    generate_response = runtime.generate(chat_request_to_generate(request))
    created = int(time.time())
    return {
        "id": f"chatcmpl-tell-{created}",
        "object": "chat.completion",
        "created": created,
        "model": request.model or MODEL_ID,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": generate_response.response,
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
        "tell": generate_response.model_dump(),
    }
