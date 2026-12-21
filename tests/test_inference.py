from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path

import pytest

import inference
from conftest import ROOT
from summarizer import (
    BaseSummarizer,
    HuggingFaceSummarizer,
    LLMResponse,
)


def fake_torch(cuda_available: bool, bf16: bool = True, memory_bytes: int = 8 * 1024**3):
    cuda = types.SimpleNamespace(
        is_available=lambda: cuda_available,
        get_device_name=lambda index: "Fake GPU",
        get_device_properties=lambda index: types.SimpleNamespace(total_memory=memory_bytes),
        is_bf16_supported=lambda: bf16,
    )
    return types.SimpleNamespace(cuda=cuda)


def test_detect_hardware_cpu_fallback_when_cuda_unavailable(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", fake_torch(False))
    info = inference.detect_hardware("auto")
    assert info.selected_device == "cpu"
    assert info.cuda_available is False
    assert info.fallback_reason and "CPU" in info.fallback_reason


def test_detect_hardware_cuda_selection(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", fake_torch(True, bf16=True))
    info = inference.detect_hardware("auto")
    assert info.selected_device == "cuda"
    assert info.gpu_name == "Fake GPU"
    assert info.gpu_memory_gb == 8.0
    assert info.bf16_supported is True


def test_explicit_cuda_request_fails_when_unavailable(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", fake_torch(False))
    with pytest.raises(RuntimeError):
        inference.detect_hardware("cuda")


def test_precision_resolution():
    assert inference.resolve_precision("cpu", "auto") == "float32"
    assert inference.resolve_precision("cuda", "auto", bf16_supported=True) == "bfloat16"
    assert inference.resolve_precision("cuda", "auto", bf16_supported=False) == "float16"
    assert inference.resolve_precision("cuda", "fp16") == "float16"
    assert inference.resolve_precision("cpu", "bf16") == "float32"
    with pytest.raises(ValueError):
        inference.resolve_precision("cpu", "int7")


def test_backend_configuration_validation():
    with pytest.raises(ValueError):
        BaseSummarizer(model="x", backend="unknown")
    with pytest.raises(ValueError):
        BaseSummarizer(model="x", local_backend="invalid")
    with pytest.raises(ValueError):
        BaseSummarizer(model="x", device="tpu")


def test_stage_model_environment_configuration(monkeypatch):
    monkeypatch.setenv("EXTRACTION_MODEL", "small/extract")
    monkeypatch.setenv("CONSOLIDATION_MODEL", "mid/consolidate")
    monkeypatch.setenv("FINAL_MODEL", "large/final")
    monkeypatch.setenv("FACTCHECK_MODEL", "fact/model")
    summarizer = BaseSummarizer(model="base")
    assert summarizer.extraction_model == "small/extract"
    assert summarizer.consolidation_model == "mid/consolidate"
    assert summarizer.final_model == "large/final"
    assert summarizer.factcheck_model == "fact/model"


def test_create_local_engine_validation_and_optional_backends(tmp_path):
    with pytest.raises(ValueError):
        inference.create_local_engine("unknown", "model")

    with pytest.raises(ValueError):
        inference.TransformersEngine(
            "model",
            device="cpu",
            quantization="2bit",
        )

    cpu_quant = inference.TransformersEngine(
        "model",
        device="cpu",
        quantization="4bit",
        cache_dir=tmp_path,
    )
    with pytest.raises(RuntimeError) as exc:
        cpu_quant.load()
    assert "CUDA" in str(exc.value)

    vllm_engine = inference.VLLMEngine("model", device="cpu")
    with pytest.raises(RuntimeError):
        vllm_engine.load()

    backtrack_engine = inference.LlamaCppEngine(model_path=tmp_path / "missing.gguf")
    with pytest.raises(RuntimeError):
        backtrack_engine.load()


def test_explicit_local_backend_selection_without_model_download(monkeypatch):
    summarizer = HuggingFaceSummarizer(
        model="fake/model",
        local_model="fake/model",
        backend="vllm",
        device="cpu",
        prefer_online=True,
        chunk_max_tokens=50,
        chunk_overlap_tokens=5,
        extraction_max_tokens=128,
        final_max_tokens=128,
        consolidation_max_tokens=128,
        model_context_tokens=4096,
    )
    called = {}

    def fake_engine(backend, system, user, max_tokens):
        called["backend"] = backend
        return LLMResponse(content="engine answer", input_tokens=3, output_tokens=2)

    monkeypatch.setattr(summarizer, "_chat_local_engine", fake_engine)
    response = summarizer._chat_with_meta("system", "user", 32)
    assert response.content == "engine answer"
    assert called["backend"] == "vllm"
    assert summarizer.provider == "huggingface-vllm"


def test_hf_online_backend_does_not_silently_fallback(monkeypatch):
    summarizer = HuggingFaceSummarizer(
        model="fake/model",
        local_model="fake/model",
        backend="hf-online",
        token=None,
        prefer_online=True,
        chunk_max_tokens=50,
        chunk_overlap_tokens=5,
        extraction_max_tokens=128,
        final_max_tokens=128,
        consolidation_max_tokens=128,
        model_context_tokens=4096,
    )
    summarizer._online_checked = True
    summarizer._use_online = False

    def fail_local(*args, **kwargs):
        raise AssertionError("local path should not be used for explicit hf-online")

    monkeypatch.setattr(summarizer, "_chat_local", fail_local)
    with pytest.raises(RuntimeError):
        summarizer._chat_with_meta("system", "user", 32)


def test_new_cli_flags_available():
    result = subprocess.run(
        [sys.executable, str(ROOT / "app" / "main.py"), "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    for flag in [
        "--semantic-dedup",
        "--no-semantic-dedup",
        "--backend",
        "--local-backend",
        "--device",
        "--precision",
        "--quantization",
        "--cpu-threads",
        "--extraction-model",
        "--consolidation-model",
        "--final-model",
        "--factcheck-model",
        "--fact-check",
        "--factcheck-sources",
        "--summary-depth",
        "--include-claim-ids",
        "--coverage-repair-attempts",
    ]:
        assert flag in result.stdout
