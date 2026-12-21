from __future__ import annotations

import logging
import os
import platform
import resource
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


logger = logging.getLogger(__name__)

SUPPORTED_BACKENDS = {
    "auto",
    "transformers",
    "vllm",
    "llamacpp",
    "hf-online",
}
SUPPORTED_PRECISIONS = {"auto", "fp32", "fp16", "bf16", "float32", "float16", "bfloat16"}
PRECISION_ALIASES = {
    "fp32": "float32",
    "float32": "float32",
    "fp16": "float16",
    "float16": "float16",
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
}


@dataclass
class HardwareInfo:
    cpu_arch: str
    cpu_name: str
    system_ram_gb: float
    torch_available: bool
    cuda_available: bool
    gpu_name: str | None
    gpu_memory_gb: float | None
    bf16_supported: bool
    selected_device: str
    fallback_reason: str | None = None


@dataclass
class BackendResponse:
    content: str
    finish_reason: str = "stop"
    input_tokens: int | None = None
    output_tokens: int | None = None
    duration_s: float = 0.0
    truncated: bool = False


def _read_cpu_name() -> str:
    try:
        text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
        for line in text.splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "unknown"


def _read_ram_gb() -> float:
    try:
        text = Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore")
        for line in text.splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                return round(kb / (1024 * 1024), 2)
    except (OSError, ValueError, IndexError):
        pass
    return 0.0


def detect_hardware(device: str = "auto") -> HardwareInfo:
    device = (device or "auto").strip().lower()
    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be one of: auto, cpu, cuda")

    cpu_arch = platform.machine() or "unknown"
    cpu_name = _read_cpu_name()
    ram_gb = _read_ram_gb()

    torch_available = False
    cuda_available = False
    gpu_name = None
    gpu_memory_gb = None
    bf16_supported = False

    try:
        import torch

        torch_available = True
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            gpu_name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            gpu_memory_gb = round(props.total_memory / (1024 ** 3), 2)
            bf16_supported = bool(
                getattr(torch.cuda, "is_bf16_supported", lambda: False)()
            )
    except Exception as exc:
        logger.debug("Torch hardware detection unavailable: %s", exc)

    selected = "cpu"
    fallback_reason: str | None = None

    if device == "cpu":
        selected = "cpu"
    elif device == "cuda":
        if not cuda_available:
            raise RuntimeError(
                "CUDA device was requested but no compatible CUDA GPU is available."
            )
        selected = "cuda"
    else:
        if cuda_available:
            selected = "cuda"
        else:
            selected = "cpu"
            if not torch_available:
                fallback_reason = "PyTorch is unavailable; using CPU."
            else:
                fallback_reason = "CUDA is unavailable; using CPU."

    return HardwareInfo(
        cpu_arch=cpu_arch,
        cpu_name=cpu_name,
        system_ram_gb=ram_gb,
        torch_available=torch_available,
        cuda_available=cuda_available,
        gpu_name=gpu_name,
        gpu_memory_gb=gpu_memory_gb,
        bf16_supported=bf16_supported,
        selected_device=selected,
        fallback_reason=fallback_reason,
    )


def resolve_precision(
    device: str,
    requested: str | None = None,
    *,
    bf16_supported: bool = False,
) -> str:
    requested = (requested or os.getenv("DTYPE") or "auto").strip().lower()
    if requested not in SUPPORTED_PRECISIONS:
        raise ValueError(
            "precision must be one of: auto, fp32, fp16, bf16"
        )

    if requested == "auto":
        if device == "cuda":
            return "bfloat16" if bf16_supported else "float16"
        return "float32"

    precision = PRECISION_ALIASES.get(requested, requested)

    if device != "cuda" and precision in {"float16", "bfloat16"}:
        logger.warning(
            "Precision %s is not selected on CPU; falling back to float32.",
            precision,
        )
        return "float32"

    return precision


def peak_ram_mb() -> float:
    try:
        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if platform.system() == "Darwin":
            return round(usage / (1024 * 1024), 2)
        return round(usage / 1024, 2)
    except Exception:
        return 0.0


def peak_vram_mb() -> float | None:
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
    except Exception:
        pass
    return None


def _normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    normalized: list[dict[str, str]] = []
    for message in messages:
        normalized.append(
            {
                "role": str(message.get("role", "user")),
                "content": str(message.get("content", "")),
            }
        )
    return normalized


class TransformersEngine:
    """Reusable local Transformers engine with CPU/CUDA and precision selection."""

    def __init__(
        self,
        model_name: str,
        *,
        cache_dir: Path = Path("models/huggingface"),
        token: str | bool = False,
        device: str = "auto",
        precision: str = "auto",
        quantization: str | None = None,
        cpu_threads: int | None = None,
    ):
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self.token = token
        self.requested_device = device
        self.requested_precision = precision
        self.quantization = (quantization or os.getenv("QUANTIZATION") or "none").lower()
        if self.quantization in {"none", "off", "false", ""}:
            self.quantization = "none"
        elif self.quantization not in {"4bit", "4-bit", "int4", "8bit", "8-bit", "int8"}:
            raise ValueError("QUANTIZATION must be one of: none, 4bit, 8bit")

        self.cpu_threads = (
            int(cpu_threads)
            if cpu_threads is not None
            else (int(os.getenv("CPU_THREADS")) if os.getenv("CPU_THREADS") else None)
        )
        self.hardware: HardwareInfo | None = None
        self.device: str | None = None
        self.precision: str | None = None
        self.tokenizer: Any = None
        self.model: Any = None
        self._torch: Any = None
        self.loaded = False

    def load(self) -> None:
        if self.loaded:
            return

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Transformers backend requires 'torch' and 'transformers'. "
                "Re-run ./setup.sh or install them manually."
            ) from exc

        hardware = detect_hardware(self.requested_device)
        self.hardware = hardware
        self.device = hardware.selected_device
        self.precision = resolve_precision(
            self.device,
            self.requested_precision,
            bf16_supported=hardware.bf16_supported,
        )
        self._torch = torch

        if self.cpu_threads:
            torch.set_num_threads(self.cpu_threads)

        dtype_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        dtype = dtype_map[self.precision]

        if self.quantization != "none" and self.device != "cuda":
            raise RuntimeError(
                "Quantized Transformers inference currently requires CUDA. "
                "Use --device cpu without quantization or install a CUDA runtime."
            )

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            "Local inference: backend=transformers model=%s device=%s precision=%s",
            self.model_name,
            self.device,
            self.precision,
        )
        if hardware.fallback_reason:
            logger.info("Device selection note: %s", hardware.fallback_reason)

        tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            cache_dir=str(self.cache_dir),
            token=self.token,
        )

        load_kwargs: dict[str, Any] = {
            "cache_dir": str(self.cache_dir),
            "token": self.token,
            "torch_dtype": dtype,
        }

        if self.quantization != "none":
            try:
                from transformers import BitsAndBytesConfig
            except ImportError as exc:
                raise RuntimeError(
                    "Quantized inference requires bitsandbytes support in transformers."
                ) from exc

            compute_dtype = torch.bfloat16 if self.precision == "bfloat16" else torch.float16
            if self.quantization in {"4bit", "4-bit", "int4"}:
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=compute_dtype,
                )
            else:
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_8bit=True,
                )
            load_kwargs.pop("torch_dtype", None)
            load_kwargs["device_map"] = "auto"
            model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                **load_kwargs,
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                **load_kwargs,
            ).to(self.device)

        model.eval()
        self.tokenizer = tokenizer
        self.model = model
        self.loaded = True

    def encode_length(self, text: str) -> int:
        if self.tokenizer is None:
            self.load()
        try:
            return len(self.tokenizer.encode(text, add_special_tokens=False))
        except Exception:
            return max(1, len(text) // 4) if text else 0

    def generate(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 512,
        temperature: float = 0.2,
        response_format: Any | None = None,
    ) -> BackendResponse:
        self.load()
        normalized = _normalize_messages(messages)
        started = time.monotonic()

        try:
            text = self.tokenizer.apply_chat_template(
                normalized,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            text = "\n\n".join(
                f"{message['role'].upper()}: {message['content']}" for message in normalized
            ) + "\n\nASSISTANT:"

        inputs = self.tokenizer([text], return_tensors="pt").to(self.device)
        input_length = inputs["input_ids"].shape[1]

        generate_kwargs: dict[str, Any] = {
            **inputs,
            "max_new_tokens": int(max_tokens),
        }
        if temperature and temperature > 0:
            generate_kwargs["do_sample"] = True
            generate_kwargs["temperature"] = float(temperature)
        else:
            generate_kwargs["do_sample"] = False

        with self._torch.no_grad():
            generated = self.model.generate(**generate_kwargs)

        output_tokens = generated[0][input_length:]
        output_count = int(output_tokens.shape[0])
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        truncated = (
            output_count >= int(max_tokens)
            and (eos_id is None or int(output_tokens[-1]) != int(eos_id))
        )
        content = self.tokenizer.decode(
            output_tokens,
            skip_special_tokens=True,
        ).strip()

        if not content:
            raise RuntimeError("Local Transformers model returned empty content.")

        return BackendResponse(
            content=content,
            finish_reason="length" if truncated else "stop",
            input_tokens=int(input_length),
            output_tokens=output_count,
            duration_s=time.monotonic() - started,
            truncated=truncated,
        )


class VLLMEngine:
    """Optional vLLM backend. Requires the optional 'vllm' package."""

    def __init__(
        self,
        model_name: str,
        *,
        device: str = "auto",
        precision: str = "auto",
        context_tokens: int | None = None,
    ):
        self.model_name = model_name
        self.requested_device = device
        self.requested_precision = precision
        self.context_tokens = context_tokens
        self.model: Any = None
        self.sampling_params_cls: Any = None
        self.hardware: HardwareInfo | None = None
        self.device: str | None = None
        self.precision: str | None = None

    def load(self) -> None:
        if self.model is not None:
            return
        try:
            from vllm import LLM, SamplingParams
        except ImportError as exc:
            raise RuntimeError(
                "vLLM backend requires the optional 'vllm' package. "
                "Install it on a supported CUDA system or use --backend transformers."
            ) from exc

        hardware = detect_hardware(self.requested_device)
        if hardware.selected_device != "cuda":
            raise RuntimeError(
                "vLLM backend requires a CUDA GPU; use --backend transformers or --device cpu."
            )
        self.hardware = hardware
        self.device = hardware.selected_device
        self.precision = resolve_precision(
            self.device,
            self.requested_precision,
            bf16_supported=hardware.bf16_supported,
        )
        self.sampling_params_cls = SamplingParams

        logger.info(
            "Local inference: backend=vllm model=%s device=%s precision=%s",
            self.model_name,
            self.device,
            self.precision,
        )

        kwargs: dict[str, Any] = {
            "model": self.model_name,
            "dtype": self.precision,
        }
        if self.context_tokens:
            kwargs["max_model_len"] = int(self.context_tokens)
        self.model = LLM(**kwargs)

    def generate(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 512,
        temperature: float = 0.2,
        response_format: Any | None = None,
    ) -> BackendResponse:
        self.load()
        normalized = _normalize_messages(messages)
        started = time.monotonic()

        params_kwargs: dict[str, Any] = {
            "max_tokens": int(max_tokens),
            "temperature": float(temperature) if temperature and temperature > 0 else 0.0,
        }
        if response_format is not None:
            try:
                params_kwargs["guided_json"] = response_format
            except Exception:
                pass

        params = self.sampling_params_cls(**params_kwargs)
        outputs = self.model.chat(
            messages=normalized,
            sampling_params=params,
            use_tqdm=False,
        )

        if not outputs:
            raise RuntimeError("vLLM returned no output.")

        first = outputs[0]
        completion = first.outputs[0] if getattr(first, "outputs", None) else first
        content = str(
            getattr(completion, "text", None)
            or (completion.get("text") if isinstance(completion, dict) else "")
        ).strip()

        if not content:
            raise RuntimeError("vLLM returned empty content.")

        finish_reason = str(
            getattr(completion, "finish_reason", None)
            or (completion.get("finish_reason") if isinstance(completion, dict) else "stop")
            or "stop"
        )
        output_tokens = getattr(completion, "token_ids", None)
        output_count = len(output_tokens) if output_tokens is not None else None

        return BackendResponse(
            content=content,
            finish_reason=finish_reason,
            input_tokens=None,
            output_tokens=output_count,
            duration_s=time.monotonic() - started,
            truncated=finish_reason.lower() in {"length", "max_tokens"},
        )


class LlamaCppEngine:
    """Optional llama.cpp GGUF backend. Requires 'llama-cpp-python' and a model path."""

    def __init__(
        self,
        model_name: str | None = None,
        *,
        model_path: Path | None = None,
        device: str = "auto",
        context_tokens: int | None = None,
        gpu_layers: int | None = None,
        cpu_threads: int | None = None,
    ):
        self.model_name = model_name or "llama.cpp"
        self.model_path = (
            Path(model_path)
            if model_path is not None
            else (
                Path(os.environ["LLAMA_CPP_MODEL_PATH"])
                if os.getenv("LLAMA_CPP_MODEL_PATH")
                else None
            )
        )
        self.requested_device = device
        self.context_tokens = context_tokens
        self.gpu_layers = (
            int(gpu_layers)
            if gpu_layers is not None
            else int(os.getenv("LLAMA_CPP_GPU_LAYERS", "0"))
        )
        self.cpu_threads = (
            int(cpu_threads)
            if cpu_threads is not None
            else (int(os.getenv("CPU_THREADS")) if os.getenv("CPU_THREADS") else None)
        )
        self.model: Any = None
        self.device: str | None = None
        self.hardware: HardwareInfo | None = None

    def load(self) -> None:
        if self.model is not None:
            return
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise RuntimeError(
                "llama.cpp backend requires optional 'llama-cpp-python'. "
                "Install it and set LLAMA_CPP_MODEL_PATH to a GGUF file."
            ) from exc

        if self.model_path is None:
            raise RuntimeError(
                "llama.cpp backend requires LLAMA_CPP_MODEL_PATH or a GGUF model path."
            )
        if not self.model_path.exists():
            raise RuntimeError(
                f"llama.cpp model path does not exist: {self.model_path}"
            )

        hardware = detect_hardware(self.requested_device)
        self.hardware = hardware
        self.device = hardware.selected_device
        if self.device == "cpu" and self.gpu_layers != 0:
            logger.warning(
                "llama.cpp requested GPU layers but no CUDA device detected; using CPU."
            )
            self.gpu_layers = 0

        logger.info(
            "Local inference: backend=llamacpp model=%s device=%s gpu_layers=%d threads=%s",
            self.model_path,
            self.device,
            self.gpu_layers,
            self.cpu_threads,
        )

        kwargs: dict[str, Any] = {
            "model_path": str(self.model_path),
            "n_gpu_layers": self.gpu_layers,
            "verbose": False,
        }
        if self.context_tokens:
            kwargs["n_ctx"] = int(self.context_tokens)
        if self.cpu_threads:
            kwargs["n_threads"] = self.cpu_threads
        self.model = Llama(**kwargs)

    def generate(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 512,
        temperature: float = 0.2,
        response_format: Any | None = None,
    ) -> BackendResponse:
        self.load()
        normalized = _normalize_messages(messages)
        started = time.monotonic()

        kwargs: dict[str, Any] = {
            "messages": normalized,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
        }
        if response_format is not None:
            kwargs["response_format"] = response_format
        try:
            result = self.model.create_chat_completion(**kwargs)
        except TypeError:
            kwargs.pop("response_format", None)
            result = self.model.create_chat_completion(**kwargs)

        content = (
            result.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
        )
        content = str(content or "").strip()
        if not content:
            raise RuntimeError("llama.cpp returned empty content.")

        finish_reason = str(
            result.get("choices", [{}])[0].get("finish_reason") or "stop"
        )
        usage = result.get("usage") or {}
        return BackendResponse(
            content=content,
            finish_reason=finish_reason,
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
            duration_s=time.monotonic() - started,
            truncated=finish_reason.lower() == "length",
        )


def create_local_engine(
    backend: str,
    model_name: str,
    *,
    cache_dir: Path = Path("models/huggingface"),
    token: str | bool = False,
    device: str = "auto",
    precision: str = "auto",
    quantization: str | None = None,
    context_tokens: int | None = None,
    cpu_threads: int | None = None,
):
    backend = (backend or "transformers").strip().lower()

    if backend == "transformers":
        return TransformersEngine(
            model_name,
            cache_dir=cache_dir,
            token=token,
            device=device,
            precision=precision,
            quantization=quantization,
            cpu_threads=cpu_threads,
        )
    if backend == "vllm":
        return VLLMEngine(
            model_name,
            device=device,
            precision=precision,
            context_tokens=context_tokens,
        )
    if backend == "llamacpp":
        return LlamaCppEngine(
            model_name=model_name,
            device=device,
            context_tokens=context_tokens,
            cpu_threads=cpu_threads,
        )
    raise ValueError(
        f"Unsupported local backend '{backend}'. "
        "Supported: transformers, vllm, llamacpp."
    )
