"""Tests for TRT-Edge-LLM ASR context bias passthrough and min_single_segment_s.

Covers the companion interface for Seeed-Solution/openvoicestream#145:
  * ``TRTEdgeLLMASRConfig.min_single_segment_s`` (default 0.15s) vs multi-segment
    ``offline_segment_min_s`` (default 0.4s) in ``_TRTEdgeLLMAccumulatingASRStream``.
  * ``TRTEdgeLLMASRBackend.transcribe(..., context=...)`` injecting a leading
    ``system`` message only when ``context.strip()`` is non-empty across worker,
    one-shot, and segmented offline paths.
  * ``TRTEdgeLLMASRBackend.create_stream(..., stream_options=...)`` parsing
    ``context`` and ``min_single_segment_s``, ignoring unknown keys, preserving
    legacy calls, and preserving ``max_slots`` / ``OWNS_RESOURCES`` contracts
    in worker streaming mode.

Runs purely on host (NumPy-only, no CUDA / no native worker).
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import math
import threading
from types import SimpleNamespace

import numpy as np
import pytest

import voxedge.backends.jetson.trt_edge_llm_asr as asr_mod
from voxedge.backends.base import ASRStream
from voxedge.backends.jetson.trt_edge_llm_asr import (
    TRTEdgeLLMASRBackend,
    TRTEdgeLLMASRConfig,
    TranscriptionResult,
    _TRTEdgeLLMAccumulatingASRStream,
    _TRTEdgeLLMStreamingASRStream,
    _float_audio_to_wav_bytes,
    build_config_from_env,
)
from voxedge.engine.asr_session_manager import ASRSessionManager


class _FakeWorkerIO:
    def __init__(self, reply_text: str = "language Chinese<asr_text>选二"):
        self.requests: list[dict] = []
        self._reply_text = reply_text

    def request(self, payload, **_kwargs):
        self.requests.append(payload)
        event = payload.get("event")
        if event == "begin":
            yield {"event": "begin_ack", "ok": True, "id": payload.get("id")}
            return
        if event == "chunk":
            if payload.get("last"):
                yield {"event": "final", "ok": True, "id": payload.get("id"), "text": ""}
            else:
                yield {"event": "partial", "ok": True, "id": payload.get("id"), "text": ""}
            return
        if event == "end":
            yield {"event": "end_ack", "ok": True, "id": payload.get("id")}
            return
        yield {
            "event": "done",
            "ok": True,
            "responses": [{"output_text": self._reply_text}],
        }


class _FakeProcess:
    def poll(self):
        return None


def _make_backend(
    config: TRTEdgeLLMASRConfig | None = None,
    *,
    worker_io: _FakeWorkerIO | None = None,
    ready: bool = True,
) -> TRTEdgeLLMASRBackend:
    backend = TRTEdgeLLMASRBackend(config or TRTEdgeLLMASRConfig())
    backend._ready = ready
    if worker_io is not None:
        backend._worker = _FakeProcess()
        backend._wio = worker_io
        backend._ensure_worker = lambda: None
    return backend


def _voiced_audio(seconds: float, sr: int = 16000) -> np.ndarray:
    n = max(1, int(round(seconds * sr)))
    t = np.arange(n, dtype=np.float32) / sr
    return (0.1 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)


# ── 1. Config & env-boundary contract ─────────────────────────────────────────


def test_config_min_single_segment_s_default_and_replace():
    cfg = TRTEdgeLLMASRConfig()
    assert cfg.min_single_segment_s == pytest.approx(0.15)
    assert cfg.offline_segment_min_s == pytest.approx(0.4)
    field_names = {f.name for f in dataclasses.fields(TRTEdgeLLMASRConfig)}
    assert "min_single_segment_s" in field_names
    replaced = dataclasses.replace(cfg, min_single_segment_s=0.22)
    assert replaced.min_single_segment_s == pytest.approx(0.22)
    assert TRTEdgeLLMASRConfig(min_single_segment_s=0.0).min_single_segment_s == 0.0


@pytest.mark.parametrize("bad_value", [-0.1, True, False, math.nan, math.inf])
def test_config_rejects_invalid_min_single_segment_s(bad_value):
    with pytest.raises(ValueError, match="min_single_segment_s"):
        TRTEdgeLLMASRConfig(min_single_segment_s=bad_value)


def test_build_config_from_env_min_single_segment_s_and_no_ovs_env_coupling():
    assert build_config_from_env({}).min_single_segment_s == pytest.approx(0.15)
    assert build_config_from_env(
        {"EDGE_LLM_ASR_MIN_SINGLE_SEGMENT_SEC": "0.25"}
    ).min_single_segment_s == pytest.approx(0.25)
    # voxedge must NOT read OVS_* ASR env vars (product-layer responsibility).
    cfg = build_config_from_env(
        {
            "OVS_ASR_MIN_SINGLE_SEGMENT_S": "0.05",
            "OVS_ASR_CONTEXT_FILE": "/tmp/should_not_be_read.txt",
            "OVS_ASR_CONTEXT_PROMPT": "forbidden",
            "OVS_ASR_FORCE_ACCUMULATE": "1",
        }
    )
    assert cfg.min_single_segment_s == pytest.approx(0.15)


# ── 2. transcribe() & _transcribe_worker() system message injection ───────────


def test_transcribe_signature_accepts_context_and_keeps_positional_compat():
    sig = inspect.signature(TRTEdgeLLMASRBackend.transcribe)
    assert list(sig.parameters) == ["self", "audio_bytes", "language", "context"]
    assert sig.parameters["language"].default == "auto"
    assert sig.parameters["context"].default is None


@pytest.mark.parametrize("context", [None, "", "   ", "\n\t  "])
def test_transcribe_worker_omits_system_message_when_context_empty(context):
    wio = _FakeWorkerIO()
    backend = _make_backend(worker_io=wio)

    backend._transcribe_worker("/tmp/mel.safetensors", 0.01, "auto", context=context)
    req_auto = wio.requests[-1]
    assert req_auto["requests"][0]["messages"] == [
        {"role": "user", "content": [{"type": "audio", "audio": "/tmp/mel.safetensors"}]}
    ]
    assert req_auto["add_generation_prompt"] is True

    backend._transcribe_worker("/tmp/mel.safetensors", 0.01, "zh", context=context)
    req_zh = wio.requests[-1]
    assert req_zh["requests"][0]["messages"] == [
        {"role": "user", "content": [{"type": "audio", "audio": "/tmp/mel.safetensors"}]},
        {"role": "assistant", "content": "language Chinese<asr_text>"},
    ]
    assert req_zh["add_generation_prompt"] is False


def test_transcribe_worker_prepends_system_message_when_context_nonempty():
    wio = _FakeWorkerIO()
    backend = _make_backend(worker_io=wio)

    backend._transcribe_worker(
        "/tmp/mel.safetensors", 0.01, "zh", context="  热词一，热词二 \n"
    )
    req = wio.requests[0]
    assert req["requests"][0]["messages"] == [
        {"role": "system", "content": "热词一，热词二"},
        {"role": "user", "content": [{"type": "audio", "audio": "/tmp/mel.safetensors"}]},
        {"role": "assistant", "content": "language Chinese<asr_text>"},
    ]
    assert req["add_generation_prompt"] is False


def test_transcribe_forwards_context_to_worker_path(monkeypatch):
    wio = _FakeWorkerIO()
    backend = _make_backend(
        TRTEdgeLLMASRConfig(use_worker=True, request_audio_wav=True),
        worker_io=wio,
    )
    wav_bytes = _float_audio_to_wav_bytes(_voiced_audio(0.5), 16000)

    res = backend.transcribe(wav_bytes, language="zh", context="热词A")
    assert res.text == "选二"
    msgs = wio.requests[0]["requests"][0]["messages"]
    assert msgs[0] == {"role": "system", "content": "热词A"}
    assert msgs[1]["role"] == "user"
    assert msgs[2] == {"role": "assistant", "content": "language Chinese<asr_text>"}


def test_transcribe_one_shot_binary_injects_and_omits_system_message(monkeypatch):
    captured_payloads: list[dict] = []

    def fake_run_binary(binary, cli_args, timeout=60, plugin_path=""):
        input_path = cli_args[cli_args.index("--inputFile") + 1]
        output_path = cli_args[cli_args.index("--outputFile") + 1]
        with open(input_path, encoding="utf-8") as fh:
            captured_payloads.append(json.load(fh))
        with open(output_path, "w", encoding="utf-8") as fh:
            json.dump({"responses": [{"output_text": "language Chinese<asr_text>好的"}]}, fh)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(asr_mod, "run_binary", fake_run_binary)
    backend = _make_backend(
        TRTEdgeLLMASRConfig(use_worker=False, request_audio_wav=True)
    )
    wav_bytes = _float_audio_to_wav_bytes(_voiced_audio(0.5), 16000)

    backend.transcribe(wav_bytes, language="zh")
    backend.transcribe(wav_bytes, language="zh", context="  ")
    backend.transcribe(wav_bytes, language="zh", context="  热词B  ")

    assert [m["role"] for m in captured_payloads[0]["requests"][0]["messages"]] == ["user"]
    assert [m["role"] for m in captured_payloads[1]["requests"][0]["messages"]] == ["user"]
    assert captured_payloads[2]["requests"][0]["messages"][0] == {
        "role": "system",
        "content": "热词B",
    }
    assert captured_payloads[2]["requests"][0]["messages"][1]["role"] == "user"


def test_transcribe_segmented_offline_forwards_context(monkeypatch):
    backend = _make_backend(
        TRTEdgeLLMASRConfig(
            offline_segment_enabled=True,
            offline_segment_threshold_s=2.0,
            offline_segment_min_s=0.4,
        )
    )
    audio = _voiced_audio(4.5)
    wav_bytes = _float_audio_to_wav_bytes(audio, 16000)

    monkeypatch.setattr(
        asr_mod,
        "_split_offline_audio",
        lambda samples, sr, max_segment_s: [samples[: sr * 2], samples[sr * 2 :]],
    )
    seen_contexts: list[str | None] = []
    real_transcribe = backend.transcribe

    def spy_transcribe(seg_wav, language="auto", context=None):
        seen_contexts.append(context)
        return TranscriptionResult(text="片段", language="Chinese", meta={})

    monkeypatch.setattr(backend, "transcribe", spy_transcribe)
    result = backend._transcribe_segmented_offline(
        audio, 16000, "zh", context="  专有名词  "
    )
    assert result.text == "片段片段"
    assert seen_contexts == ["专有名词", "专有名词"]

    # Calling top-level transcribe() on >threshold audio also propagates context.
    seen_contexts.clear()
    monkeypatch.setattr(
        backend,
        "_transcribe_segmented_offline",
        lambda a, sr, lang, *, context=None: (
            seen_contexts.append(context)
            or TranscriptionResult(text="ok", language="Chinese", meta={})
        ),
    )
    real_transcribe(wav_bytes, language="zh", context="顶层热词")
    assert seen_contexts == ["顶层热词"]


# ── 3. create_stream() & _TRTEdgeLLMAccumulatingASRStream ─────────────────────


def test_create_stream_signature_and_backward_compatibility():
    sig = inspect.signature(TRTEdgeLLMASRBackend.create_stream)
    assert list(sig.parameters) == ["self", "language", "stream_options"]
    assert sig.parameters["language"].default == "auto"
    assert sig.parameters["stream_options"].default is None

    backend = _make_backend(TRTEdgeLLMASRConfig(stream_mode="accumulate"))
    s_default = backend.create_stream()
    s_pos = backend.create_stream("zh")
    s_opts = backend.create_stream(
        language="zh",
        stream_options={"vad_endpoint_silence_ms": 1500, "unknown_key": "ignored"},
    )
    assert isinstance(s_default, _TRTEdgeLLMAccumulatingASRStream)
    assert isinstance(s_pos, _TRTEdgeLLMAccumulatingASRStream)
    assert isinstance(s_opts, _TRTEdgeLLMAccumulatingASRStream)

    with pytest.raises(TypeError, match="stream_options must be a mapping"):
        backend.create_stream(language="zh", stream_options=["not", "a", "dict"])


def test_accumulating_stream_single_vs_multi_segment_floor(monkeypatch):
    backend = _make_backend(
        TRTEdgeLLMASRConfig(
            stream_mode="accumulate",
            min_single_segment_s=0.15,
            offline_segment_min_s=0.4,
        )
    )
    calls: list[tuple[int, str, dict]] = []

    def fake_transcribe(wav_bytes, language="auto", **kwargs):
        calls.append((len(wav_bytes), language, kwargs))
        return TranscriptionResult(text="选二", language="Chinese")

    monkeypatch.setattr(backend, "transcribe", fake_transcribe)

    # Single segment 0.25s (>= 0.15s, < 0.4s) → MUST be transcribed.
    monkeypatch.setattr(asr_mod, "_split_at_silence_vad", lambda a: [a])
    stream = backend.create_stream(language="zh")
    stream.accept_waveform(16000, _voiced_audio(0.25))
    text, lang = stream.finalize()
    assert text == "选二"
    assert lang == "Chinese"
    assert len(calls) == 1
    assert calls[0][2] == {}  # no context kwarg when unset

    # Single segment 0.10s (< 0.15s) → dropped.
    calls.clear()
    stream_too_short = backend.create_stream(language="zh")
    stream_too_short.accept_waveform(16000, _voiced_audio(0.10))
    assert stream_too_short.finalize() == ("", None)
    assert calls == []

    # Multi-segment [1.0s, 0.25s] → keeps offline_segment_min_s=0.4s, so 0.25s skipped.
    calls.clear()
    seg_long = _voiced_audio(1.0)
    seg_short = _voiced_audio(0.25)
    monkeypatch.setattr(asr_mod, "_split_at_silence_vad", lambda _a: [seg_long, seg_short])
    stream_multi = backend.create_stream(language="zh")
    stream_multi.accept_waveform(16000, np.concatenate([seg_long, seg_short]))
    text, _ = stream_multi.finalize()
    assert text == "选二"
    assert len(calls) == 1


def test_accumulating_stream_options_override_min_single_segment_s_and_context(
    monkeypatch, caplog
):
    backend = _make_backend(
        TRTEdgeLLMASRConfig(
            stream_mode="accumulate",
            min_single_segment_s=0.35,
            offline_segment_min_s=0.4,
        )
    )
    calls: list[dict] = []

    def fake_transcribe(wav_bytes, language="auto", **kwargs):
        calls.append({"language": language, "kwargs": kwargs})
        return TranscriptionResult(text="好的", language="Chinese")

    monkeypatch.setattr(backend, "transcribe", fake_transcribe)
    monkeypatch.setattr(asr_mod, "_split_at_silence_vad", lambda a: [a])

    # Config floor 0.35s drops 0.25s utterance by default.
    s1 = backend.create_stream(language="zh")
    s1.accept_waveform(16000, _voiced_audio(0.25))
    assert s1.finalize() == ("", None)
    assert calls == []

    # stream_options override lowers floor to 0.15s and forwards context.
    s2 = backend.create_stream(
        language="zh",
        stream_options={
            "min_single_segment_s": 0.15,
            "context": "  选一、选二、好的  ",
            "vad_endpoint_silence_ms": 1200,
        },
    )
    s2.accept_waveform(16000, _voiced_audio(0.25))
    text, lang = s2.finalize()
    assert text == "好的"
    assert lang == "Chinese"
    assert calls == [{"language": "zh", "kwargs": {"context": "选一、选二、好的"}}]

    # Zero floor (0.0) is valid and distinct from None.
    calls.clear()
    s3 = backend.create_stream(
        language="zh",
        stream_options={"min_single_segment_s": 0.0, "context": "   "},
    )
    s3.accept_waveform(16000, _voiced_audio(0.05))
    assert s3.finalize() == ("好的", "Chinese")
    assert calls == [{"language": "zh", "kwargs": {}}]

    # Invalid stream_options['min_single_segment_s'] warns and falls back to config (0.35s).
    calls.clear()
    with caplog.at_level("WARNING"):
        s4 = backend.create_stream(
            language="zh",
            stream_options={"min_single_segment_s": -0.5},
        )
    s4.accept_waveform(16000, _voiced_audio(0.25))
    assert s4.finalize() == ("", None)
    assert any("min_single_segment_s" in r.message for r in caplog.records)


def test_asr_session_manager_forwards_stream_options_to_trt_backend(monkeypatch):
    backend = _make_backend(TRTEdgeLLMASRConfig(stream_mode="accumulate"))
    mgr = ASRSessionManager(
        backend,
        language="zh",
        stream_options={"context": "会话热词", "min_single_segment_s": 0.18},
    )
    stream = mgr._new_stream_sync()
    assert isinstance(stream, _TRTEdgeLLMAccumulatingASRStream)
    assert stream._context == "会话热词"
    assert stream._min_single_segment_s == pytest.approx(0.18)


# ── 4. Worker streaming mode, begin["context"], max_slots & OWNS_RESOURCES ───


def test_streaming_worker_mode_sends_begin_context_and_preserves_contracts(monkeypatch):
    wio = _FakeWorkerIO()
    backend = _make_backend(
        TRTEdgeLLMASRConfig(stream_mode="worker", max_slots=2),
        worker_io=wio,
    )

    cap = backend.concurrency_capability()
    assert cap.supports_parallel is True
    assert cap.max_concurrent == 2

    # Non-empty context populates begin["context"] without switching stream class.
    s_ctx = backend.create_stream(
        language="zh",
        stream_options={"context": "  流式热词  ", "min_single_segment_s": 0.15},
    )
    assert isinstance(s_ctx, _TRTEdgeLLMStreamingASRStream)
    assert wio.requests[0]["event"] == "begin"
    assert wio.requests[0]["context"] == "流式热词"
    assert wio.requests[0]["force_language"] == "zh"

    # Empty-final offline rescue forwards context to backend.transcribe.
    rescue_calls: list[dict] = []

    def fake_transcribe(wav_bytes, language="auto", **kwargs):
        rescue_calls.append({"language": language, "kwargs": kwargs})
        return TranscriptionResult(text="流式兜底", language="Chinese")

    monkeypatch.setattr(backend, "transcribe", fake_transcribe)
    s_ctx._audio_accum = _voiced_audio(0.6)
    text, lang = s_ctx.finalize()
    assert text == "流式兜底"
    assert lang == "Chinese"
    assert rescue_calls == [{"language": "zh", "kwargs": {"context": "流式热词"}}]
    # finalize() closes stream cleanly.
    assert s_ctx._closed is True

    # Blank/absent context keeps begin["context"] == "" (byte-identical legacy).
    wio.requests.clear()
    s_plain = backend.create_stream(language="auto")
    assert isinstance(s_plain, _TRTEdgeLLMStreamingASRStream)
    assert wio.requests[0]["event"] == "begin"
    assert wio.requests[0]["context"] == ""
    assert "force_language" not in wio.requests[0]
    s_plain.close()
    assert any(req.get("event") == "end" for req in wio.requests)


def test_owns_resources_contract_preserved():
    assert _TRTEdgeLLMAccumulatingASRStream.OWNS_RESOURCES is False
    assert _TRTEdgeLLMStreamingASRStream.OWNS_RESOURCES is True
    assert _TRTEdgeLLMStreamingASRStream.close is not ASRStream.close
