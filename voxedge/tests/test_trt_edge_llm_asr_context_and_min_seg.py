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
import io
import json
import math
import threading
import time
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
    _normalize_context,
    _parse_min_single_segment_s,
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
    pid = 4242

    def poll(self):
        return None


def _make_backend(
    config: TRTEdgeLLMASRConfig | None = None,
    *,
    worker_io: _FakeWorkerIO | None = None,
    ready: bool = True,
    supports_stream_context: bool = False,
) -> TRTEdgeLLMASRBackend:
    backend = TRTEdgeLLMASRBackend(config or TRTEdgeLLMASRConfig())
    backend._ready = ready
    backend._supports_stream_context = supports_stream_context
    if worker_io is not None:
        backend._worker = _FakeProcess()
        backend._wio = worker_io
        backend._ensure_worker = lambda: None
    return backend


class _FakePopen:
    def __init__(self, ready_payload: dict, *, pid: int = 4242):
        self.pid = pid
        self.stdin = io.StringIO()
        self.stdout = io.StringIO(json.dumps(ready_payload) + "\n")
        self.stderr = io.StringIO("")
        self._returncode = None

    def poll(self):
        return self._returncode

    def terminate(self):
        self._returncode = 0

    def wait(self, timeout=None):
        self._returncode = 0
        return 0


def _voiced_audio(seconds: float, sr: int = 16000) -> np.ndarray:
    n = max(1, int(round(seconds * sr)))
    t = np.arange(n, dtype=np.float32) / sr
    return (0.1 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)


# ── 1. Config & env-boundary contract ─────────────────────────────────────────


# Expected exact field order from baseline commit 4982f94 (pre-PR #19).
_BASELINE_4982F94_CONFIG_FIELDS = [
    "asr_binary",
    "worker_binary",
    "plugin_path",
    "engine_dir",
    "audio_encoder_dir",
    "use_worker",
    "mel_tensor_name",
    "max_mel_frames",
    "max_slots",
    "require_ifb",
    "stream_mode",
    "stream_chunk_sec",
    "stream_unfixed_chunks",
    "stream_unfixed_tokens",
    "segment_cap_sec",
    "mel_settings_path",
    "mel_filters_path",
    "request_audio_wav",
    "temperature",
    "top_p",
    "top_k",
    "max_generate_length",
    "min_audio_frames",
    "collapse_repetition",
    "offline_segment_enabled",
    "offline_segment_threshold_s",
    "offline_segment_min_s",
    "offline_rescue_max_words",
    "worker_warmup",
    "prewarm_max",
    "worker_cuda_graph",
    "extra_worker_env",
    "artifact_ref",
]


def test_config_positional_backward_compat_with_4982f94():
    field_names = [f.name for f in dataclasses.fields(TRTEdgeLLMASRConfig)]
    assert field_names[: len(_BASELINE_4982F94_CONFIG_FIELDS)] == (
        _BASELINE_4982F94_CONFIG_FIELDS
    )
    assert field_names[len(_BASELINE_4982F94_CONFIG_FIELDS) :] == [
        "min_single_segment_s",
        "max_context_bytes",
    ]

    positional_values = [
        "/bin/asr",
        "/bin/worker",
        "/lib/plugin.so",
        "/engines/llm",
        "/engines/audio",
        False,
        "custom_mel",
        4096,
        3,
        True,
        "worker",
        0.25,
        4,
        7,
        4.5,
        "/tmp/mel_settings.json",
        "/tmp/mel_filters.bin",
        True,
        0.7,
        0.9,
        4,
        128,
        50,
        False,
        False,
        8.0,
        0.6,
        2,
        False,
        3,
        "1",
        {"FOO": "bar"},
        "artifact-v1",
    ]
    cfg = TRTEdgeLLMASRConfig(*positional_values)
    for name, expected in zip(_BASELINE_4982F94_CONFIG_FIELDS, positional_values):
        assert getattr(cfg, name) == expected
    assert cfg.min_single_segment_s == pytest.approx(0.15)
    assert cfg.max_context_bytes == 2048


def test_config_min_single_segment_s_default_and_replace():
    cfg = TRTEdgeLLMASRConfig()
    assert cfg.min_single_segment_s == pytest.approx(0.15)
    assert cfg.offline_segment_min_s == pytest.approx(0.4)
    assert cfg.max_context_bytes == 2048
    field_names = {f.name for f in dataclasses.fields(TRTEdgeLLMASRConfig)}
    assert "min_single_segment_s" in field_names
    assert "max_context_bytes" in field_names
    replaced = dataclasses.replace(
        cfg, min_single_segment_s=0.22, max_context_bytes=512
    )
    assert replaced.min_single_segment_s == pytest.approx(0.22)
    assert replaced.max_context_bytes == 512
    assert TRTEdgeLLMASRConfig(min_single_segment_s=0.0).min_single_segment_s == 0.0


@pytest.mark.parametrize("bad_value", [-0.1, True, False, math.nan, math.inf, 10**1000])
def test_config_rejects_invalid_min_single_segment_s(bad_value):
    with pytest.raises(ValueError, match="min_single_segment_s"):
        TRTEdgeLLMASRConfig(min_single_segment_s=bad_value)


@pytest.mark.parametrize("bad_value", [0, -1, True, False, 1.5, "2048", None])
def test_config_rejects_invalid_max_context_bytes(bad_value):
    with pytest.raises(ValueError, match="max_context_bytes"):
        TRTEdgeLLMASRConfig(max_context_bytes=bad_value)


def test_build_config_from_env_min_single_segment_s_and_no_ovs_env_coupling(tmp_path):
    assert build_config_from_env({}).min_single_segment_s == pytest.approx(0.15)
    assert build_config_from_env({}).max_context_bytes == 2048
    assert build_config_from_env(
        {"EDGE_LLM_ASR_MIN_SINGLE_SEGMENT_SEC": "0.25"}
    ).min_single_segment_s == pytest.approx(0.25)
    assert build_config_from_env(
        {"EDGE_LLM_ASR_MAX_CONTEXT_BYTES": "1024"}
    ).max_context_bytes == 1024

    # Empty string env vars fall back to defaults without raising ValueError.
    empty_env_cfg = build_config_from_env(
        {
            "EDGE_LLM_ASR_MIN_SINGLE_SEGMENT_SEC": "",
            "EDGE_LLM_ASR_MAX_CONTEXT_BYTES": "   ",
        }
    )
    assert empty_env_cfg.min_single_segment_s == pytest.approx(0.15)
    assert empty_env_cfg.max_context_bytes == 2048

    # Manifest null values fall back to defaults without raising ValueError.
    manifest_null = tmp_path / "manifest_null.json"
    manifest_null.write_text(
        json.dumps({"min_single_segment_s": None, "max_context_bytes": None}),
        encoding="utf-8",
    )
    null_cfg = build_config_from_env({"EDGE_LLM_ASR_MANIFEST": str(manifest_null)})
    assert null_cfg.min_single_segment_s == pytest.approx(0.15)
    assert null_cfg.max_context_bytes == 2048

    # Manifest explicit values apply when env vars are absent or empty.
    manifest_vals = tmp_path / "manifest_vals.json"
    manifest_vals.write_text(
        json.dumps({"min_single_segment_s": 0.2, "max_context_bytes": 512}),
        encoding="utf-8",
    )
    val_cfg = build_config_from_env(
        {
            "EDGE_LLM_ASR_MANIFEST": str(manifest_vals),
            "EDGE_LLM_ASR_MIN_SINGLE_SEGMENT_SEC": "",
            "EDGE_LLM_ASR_MAX_CONTEXT_BYTES": "",
        }
    )
    assert val_cfg.min_single_segment_s == pytest.approx(0.2)
    assert val_cfg.max_context_bytes == 512

    # voxedge must NOT read OVS_* ASR env vars (product-layer responsibility).
    cfg = build_config_from_env(
        {
            "OVS_ASR_MIN_SINGLE_SEGMENT_S": "0.05",
            "OVS_ASR_MAX_CONTEXT_BYTES": "64",
            "OVS_ASR_CONTEXT_FILE": "/tmp/should_not_be_read.txt",
            "OVS_ASR_CONTEXT_PROMPT": "forbidden",
            "OVS_ASR_FORCE_ACCUMULATE": "1",
        }
    )
    assert cfg.min_single_segment_s == pytest.approx(0.15)
    assert cfg.max_context_bytes == 2048


# ── 1b. Context normalization, sanitization & UTF-8 byte cap ─────────────────


@pytest.mark.parametrize("bad_ctx", [False, True, [], {}, 123, 3.14, b"bytes"])
def test_normalize_context_ignores_non_str_without_coercion(bad_ctx, caplog):
    caplog.clear()
    with caplog.at_level("WARNING"):
        assert _normalize_context(bad_ctx) is None
    assert any("non-str" in r.message for r in caplog.records)

    wio = _FakeWorkerIO()
    backend = _make_backend(worker_io=wio)
    backend._transcribe_worker("/tmp/mel.safetensors", 0.01, "zh", context=bad_ctx)
    assert [m["role"] for m in wio.requests[0]["requests"][0]["messages"]] == [
        "user",
        "assistant",
    ]


def test_normalize_context_strips_nul_and_surrogates():
    raw = "  \x00热词\ud800一，\udfff热词二\x00  "
    cleaned = _normalize_context(raw)
    assert cleaned == "热词一，热词二"
    assert "\x00" not in cleaned
    assert cleaned.encode("utf-8") == "热词一，热词二".encode("utf-8")
    assert _normalize_context("\x00\ud800\udfff   ") is None


def test_normalize_context_truncates_utf8_safely_at_delimiter(caplog):
    # "词一，词二，词三" -> each CJK/fullwidth char is 3 bytes:
    # "词一，" = 9 bytes, "词一，词二" = 15 bytes, "词一，词二，" = 18 bytes,
    # "词一，词二，词" = 21 bytes.
    text = "词一，词二，词三"
    with caplog.at_level("WARNING"):
        truncated = _normalize_context(text, max_bytes=22)
    assert truncated == "词一，词二"
    assert len(truncated.encode("utf-8")) <= 22
    assert any("Truncating ASR context" in r.message for r in caplog.records)

    # ASCII comma delimiter.
    caplog.clear()
    with caplog.at_level("WARNING"):
        ascii_trunc = _normalize_context("alpha,beta,gamma,delta", max_bytes=13)
    assert ascii_trunc == "alpha,beta"
    assert len(ascii_trunc.encode("utf-8")) <= 13
    assert any("Truncating ASR context" in r.message for r in caplog.records)

    # Multi-byte characters with no delimiter never split a UTF-8 sequence.
    caplog.clear()
    with caplog.at_level("WARNING"):
        no_delim = _normalize_context("一二三四五六", max_bytes=10)
    assert no_delim == "一二三"
    assert len(no_delim.encode("utf-8")) == 9

    # Config max_context_bytes is enforced on transcribe_worker & create_stream.
    wio = _FakeWorkerIO()
    backend = _make_backend(
        TRTEdgeLLMASRConfig(stream_mode="worker", max_context_bytes=12),
        worker_io=wio,
        supports_stream_context=True,
    )
    stream = backend.create_stream(language="zh", stream_options={"context": "a,b,c,d,e,f,g,h"})
    assert len(wio.requests[0]["context"].encode("utf-8")) <= 12
    assert stream.context_applied is True

    wio.requests.clear()
    backend._transcribe_worker("/tmp/mel.safetensors", 0.01, "zh", context="一二三四五六")
    sys_msg = wio.requests[0]["requests"][0]["messages"][0]
    assert sys_msg["role"] == "system"
    assert sys_msg["content"] == "一二三四"
    assert len(sys_msg["content"].encode("utf-8")) <= 12


def test_parse_min_single_segment_s_handles_overflow_error(caplog):
    with caplog.at_level("WARNING"):
        assert _parse_min_single_segment_s(10**1000) is None
    assert any("min_single_segment_s" in r.message for r in caplog.records)


def test_min_single_segment_s_zero_guards_sub_10ms_audio():
    backend = _make_backend(
        TRTEdgeLLMASRConfig(
            stream_mode="accumulate",
            min_single_segment_s=0.0,
            request_audio_wav=False,
        )
    )
    tiny = _voiced_audio(0.005)  # 5ms = 80 samples (< 160-sample HOP_LENGTH)
    tiny_wav = _float_audio_to_wav_bytes(tiny, 16000)

    # Direct transcribe() must guard before audio_bytes_to_mel (no 0-frame ValueError).
    res = backend.transcribe(tiny_wav, language="zh")
    assert res.text == ""
    assert res.language is None
    assert res.meta.get("skipped_short_audio") is True

    # Also with offline_segment_enabled=False.
    backend_no_seg = _make_backend(
        TRTEdgeLLMASRConfig(
            stream_mode="accumulate",
            min_single_segment_s=0.0,
            offline_segment_enabled=False,
            request_audio_wav=False,
        )
    )
    res2 = backend_no_seg.transcribe(tiny_wav, language="zh")
    assert res2.text == ""
    assert res2.language is None
    assert res2.meta.get("skipped_short_audio") is True

    # Accumulating stream finalize() with min_single_segment_s=0.0 returns empty safely.
    stream = backend.create_stream(
        language="zh", stream_options={"min_single_segment_s": 0.0}
    )
    stream.accept_waveform(16000, tiny)
    assert stream.finalize() == ("", None)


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
    assert s2.supports_stream_context is True
    assert s2.context_applied is True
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
    assert s3.supports_stream_context is True
    assert s3.context_applied is False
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


# ── 4. Worker streaming mode, ready capability bit, max_slots & OWNS_RESOURCES


@pytest.mark.parametrize(
    "ready_extra,expected",
    [
        ({}, False),
        ({"supports_stream_context": False}, False),
        ({"supports_stream_context": 1}, False),
        ({"supports_stream_context": "true"}, False),
        ({"supports_stream_context": True}, True),
    ],
)
def test_ensure_worker_parses_supports_stream_context_and_uses_utf8(
    monkeypatch, ready_extra, expected
):
    popen_kwargs: dict = {}

    def fake_popen(cmd, **kwargs):
        popen_kwargs.update(kwargs)
        return _FakePopen({"event": "ready", **ready_extra})

    class _DummyWIO:
        def __init__(self, worker, **_kwargs):
            self.worker = worker

        def close(self):
            pass

    monkeypatch.setattr(asr_mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(asr_mod, "WorkerIO", _DummyWIO)

    backend = TRTEdgeLLMASRBackend(TRTEdgeLLMASRConfig(worker_binary="fake-worker"))
    assert backend.supports_stream_context is False
    with backend._worker_lock:
        backend._ensure_worker()
    assert popen_kwargs.get("text") is True
    assert popen_kwargs.get("encoding") == "utf-8"
    assert backend.supports_stream_context is expected
    assert backend.runtime_diagnostics()["supports_stream_context"] is expected

    backend.restart_worker()
    assert backend.supports_stream_context is False


def test_streaming_worker_mode_unsupported_context_warns_and_preserves_fallback(
    monkeypatch, caplog
):
    wio = _FakeWorkerIO()
    backend = _make_backend(
        TRTEdgeLLMASRConfig(stream_mode="worker", max_slots=2),
        worker_io=wio,
        supports_stream_context=False,
    )

    cap = backend.concurrency_capability()
    assert cap.supports_parallel is True
    assert cap.max_concurrent == 2
    assert backend.supports_stream_context is False

    # Worker without supports_stream_context: warn, keep begin["context"] == "",
    # report context_applied == False, and keep context for offline rescue.
    with caplog.at_level("WARNING"):
        s_ctx = backend.create_stream(
            language="zh",
            stream_options={"context": "  流式热词  ", "min_single_segment_s": 0.15},
        )
    assert isinstance(s_ctx, _TRTEdgeLLMStreamingASRStream)
    assert s_ctx.supports_stream_context is False
    assert s_ctx.context_applied is False
    assert wio.requests[0]["event"] == "begin"
    assert wio.requests[0]["context"] == ""
    assert wio.requests[0]["force_language"] == "zh"
    assert any("supports_stream_context" in r.message for r in caplog.records)

    # Empty-final offline rescue still forwards context to backend.transcribe.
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
    assert s_ctx.context_applied is False
    assert s_ctx._closed is True

    # Blank/absent context keeps begin["context"] == "" (byte-identical legacy).
    wio.requests.clear()
    s_plain = backend.create_stream(language="auto")
    assert isinstance(s_plain, _TRTEdgeLLMStreamingASRStream)
    assert s_plain.context_applied is False
    assert wio.requests[0]["event"] == "begin"
    assert wio.requests[0]["context"] == ""
    assert "force_language" not in wio.requests[0]
    s_plain.close()
    assert any(req.get("event") == "end" for req in wio.requests)


def test_streaming_worker_mode_supported_context_sends_begin_context(caplog):
    wio = _FakeWorkerIO()
    backend = _make_backend(
        TRTEdgeLLMASRConfig(stream_mode="worker", max_slots=2),
        worker_io=wio,
        supports_stream_context=True,
    )
    assert backend.supports_stream_context is True

    with caplog.at_level("WARNING"):
        s_ctx = backend.create_stream(
            language="zh",
            stream_options={"context": "  流式热词  "},
        )
    assert isinstance(s_ctx, _TRTEdgeLLMStreamingASRStream)
    assert s_ctx.supports_stream_context is True
    assert s_ctx.context_applied is True
    assert wio.requests[0]["event"] == "begin"
    assert wio.requests[0]["context"] == "流式热词"
    assert not any("supports_stream_context" in r.message for r in caplog.records)
    s_ctx.close()

    wio.requests.clear()
    s_empty = backend.create_stream(language="zh", stream_options={"context": "   "})
    assert s_empty.supports_stream_context is True
    assert s_empty.context_applied is False
    assert wio.requests[0]["context"] == ""
    s_empty.close()


def test_normalize_context_strips_control_chars_and_preserves_newlines_tabs():
    assert _normalize_context("a\x01b\x1b\x7f\x85c\r\nd\te") == "abc\nd\te"
    assert _normalize_context("a\rb") == "ab"
    assert _normalize_context("a\rb,c", max_bytes=2) == "ab"
    assert _normalize_context("a\r\nb") == "a\nb"
    assert _normalize_context("\x00\x01\x1b\x7f\x85\r   ") is None


def test_normalize_context_exact_delimiter_boundary_preserves_complete_hotwords(caplog):
    # Exact-fit ASCII delimiter boundary ("a,b" == 3 bytes followed by ",").
    with caplog.at_level("WARNING"):
        assert _normalize_context("a,b,c", max_bytes=3) == "a,b"

    # Exact-fit fullwidth Chinese comma boundary ("词一，词二" == 15 bytes, followed by "，").
    text = "词一，词二，词三"
    assert _normalize_context(text, max_bytes=15) == "词一，词二"
    # 16 bytes cuts 1 byte into the 3-byte fullwidth comma: still ends cleanly at "词一，词二".
    assert _normalize_context(text, max_bytes=16) == "词一，词二"
    # 18 bytes includes the trailing fullwidth comma: trailing comma is stripped cleanly.
    assert _normalize_context(text, max_bytes=18) == "词一，词二"
    # Cap smaller than first multi-byte char returns None cleanly.
    assert _normalize_context("一二", max_bytes=2) is None


def _install_scripted_worker_factory(monkeypatch, ready_payloads: list[dict | Exception]):
    """Patch subprocess.Popen and WorkerIO to script sequential worker launches."""
    procs: list[_FakePopen] = []
    wios: list[_FakeWorkerIO] = []
    idx = {"n": 0}

    def fake_popen(cmd, **kwargs):
        item = ready_payloads[idx["n"]]
        idx["n"] += 1
        if isinstance(item, Exception):
            raise item
        proc = _FakePopen(item, pid=5000 + idx["n"])
        procs.append(proc)
        return proc

    class _ScriptedWorkerIO(_FakeWorkerIO):
        def __init__(self, worker, **kwargs):
            super().__init__()
            self.worker = worker
            self.telemetry_callback = kwargs.get("telemetry_callback")
            self.closed = False
            wios.append(self)

        def close(self):
            self.closed = True

    monkeypatch.setattr(asr_mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(asr_mod, "WorkerIO", _ScriptedWorkerIO)
    return procs, wios


def test_streaming_worker_restart_rebinds_stream_context_capability(monkeypatch, caplog):
    """After restart_worker(), the first context stream must bind to the respawned worker."""
    _procs, wios = _install_scripted_worker_factory(
        monkeypatch,
        [
            {"event": "ready", "supports_stream_context": True},
            {"event": "ready", "supports_stream_context": True},
        ],
    )
    backend = TRTEdgeLLMASRBackend(
        TRTEdgeLLMASRConfig(stream_mode="worker", worker_binary="fake-worker")
    )
    backend._ready = True
    with backend._worker_lock:
        backend._ensure_worker()
    assert backend.supports_stream_context is True

    backend.restart_worker()
    assert backend.supports_stream_context is False

    # First stream after restart triggers lazy _ensure_worker() inside _begin().
    caplog.clear()
    with caplog.at_level("WARNING"):
        stream = backend.create_stream(
            language="zh", stream_options={"context": "重启热词"}
        )
    assert backend.supports_stream_context is True
    assert stream.supports_stream_context is True
    assert stream.context_applied is True
    assert wios[-1].requests[0]["event"] == "begin"
    assert wios[-1].requests[0]["context"] == "重启热词"
    assert not any("supports_stream_context" in r.message for r in caplog.records)
    stream.close()


def test_streaming_worker_idle_crash_rebinds_capability_both_directions(monkeypatch, caplog):
    """Idle worker death followed by replacement must match the replacement's capability."""
    procs, wios = _install_scripted_worker_factory(
        monkeypatch,
        [
            {"event": "ready", "supports_stream_context": True},
            {"event": "ready"},  # unsupported replacement
            {"event": "ready", "supports_stream_context": True},  # supported replacement
        ],
    )
    backend = TRTEdgeLLMASRBackend(
        TRTEdgeLLMASRConfig(stream_mode="worker", worker_binary="fake-worker")
    )
    backend._ready = True
    with backend._worker_lock:
        backend._ensure_worker()
    assert backend.supports_stream_context is True

    # Worker #1 dies while idle (no _clear_worker_if_current called).
    procs[0]._returncode = 1
    assert backend.supports_stream_context is False

    # Replacement #2 is unsupported -> must NOT send begin["context"] and must warn.
    caplog.clear()
    with caplog.at_level("WARNING"):
        s_downgraded = backend.create_stream(
            language="zh", stream_options={"context": "降级热词"}
        )
    assert backend.supports_stream_context is False
    assert s_downgraded.supports_stream_context is False
    assert s_downgraded.context_applied is False
    assert wios[1].requests[0]["context"] == ""
    assert any("supports_stream_context" in r.message for r in caplog.records)
    s_downgraded.close()

    # Worker #2 dies while idle -> replacement #3 IS supported -> must send context.
    procs[1]._returncode = 1
    caplog.clear()
    with caplog.at_level("WARNING"):
        s_upgraded = backend.create_stream(
            language="zh", stream_options={"context": "升级热词"}
        )
    assert backend.supports_stream_context is True
    assert s_upgraded.supports_stream_context is True
    assert s_upgraded.context_applied is True
    assert wios[2].requests[0]["context"] == "升级热词"
    assert not any("supports_stream_context" in r.message for r in caplog.records)
    s_upgraded.close()


def test_streaming_worker_rotation_renegotiates_capability_on_replacement(
    monkeypatch, caplog
):
    """_rotate_segment() calling _begin() must renegotiate against a replaced worker."""
    procs, wios = _install_scripted_worker_factory(
        monkeypatch,
        [
            {"event": "ready", "supports_stream_context": True},
            {"event": "ready"},  # unsupported replacement before rotation
            {"event": "ready", "supports_stream_context": True},  # supported again
        ],
    )
    backend = TRTEdgeLLMASRBackend(
        TRTEdgeLLMASRConfig(stream_mode="worker", worker_binary="fake-worker")
    )
    backend._ready = True
    with backend._worker_lock:
        backend._ensure_worker()

    stream = backend.create_stream(
        language="zh", stream_options={"context": "轮转热词"}
    )
    assert stream.supports_stream_context is True
    assert stream.context_applied is True
    assert wios[0].requests[0]["context"] == "轮转热词"

    # Simulate worker #1 dying right after segment 1's final chunk returns,
    # before rotation's next _begin().
    orig_send_chunk = stream._send_chunk

    def send_chunk_then_crash(*, last: bool):
        resp = orig_send_chunk(last=last)
        procs[0]._returncode = 1
        return resp

    monkeypatch.setattr(stream, "_send_chunk", send_chunk_then_crash)
    caplog.clear()
    with caplog.at_level("WARNING"):
        stream._rotate_segment()
    assert stream.supports_stream_context is False
    assert stream.context_applied is False
    assert wios[1].requests[0]["event"] == "begin"
    assert wios[1].requests[0]["context"] == ""
    assert any("supports_stream_context" in r.message for r in caplog.records)

    # Now worker #2 dies before next rotation and worker #3 supports context again.
    def send_chunk_then_upgrade(*, last: bool):
        resp = orig_send_chunk(last=last)
        procs[1]._returncode = 1
        return resp

    monkeypatch.setattr(stream, "_send_chunk", send_chunk_then_upgrade)
    caplog.clear()
    with caplog.at_level("WARNING"):
        stream._rotate_segment()
    assert stream.supports_stream_context is True
    assert stream.context_applied is True
    assert wios[2].requests[0]["event"] == "begin"
    assert wios[2].requests[0]["context"] == "轮转热词"
    assert not any("supports_stream_context" in r.message for r in caplog.records)
    stream.close()


def test_failed_replacement_and_live_failure_clear_stale_stream_context_diagnostics(
    monkeypatch,
):
    """Dead-worker replacement failure and live-worker failure never report stale True."""
    procs, wios = _install_scripted_worker_factory(
        monkeypatch,
        [
            {"event": "ready", "supports_stream_context": True},
            {"event": "not_ready"},  # bad handshake on replacement
            OSError("spawn failed"),  # launch exception
        ],
    )
    backend = TRTEdgeLLMASRBackend(
        TRTEdgeLLMASRConfig(stream_mode="worker", worker_binary="fake-worker")
    )
    backend._ready = True
    with backend._worker_lock:
        backend._ensure_worker()
    assert backend.supports_stream_context is True
    assert backend.runtime_diagnostics()["supports_stream_context"] is True

    # Worker dies while idle -> diagnostics immediately drop stale provenance
    # even BEFORE replacement runs.
    procs[0]._returncode = 1
    idle_dead_diag = backend.runtime_diagnostics()
    assert backend.supports_stream_context is False
    assert idle_dead_diag["supports_stream_context"] is False
    assert idle_dead_diag["validated_ready"] == {}

    # Replacement fails handshake -> stale metadata stays cleared.
    with pytest.raises(RuntimeError, match="did not become ready"):
        with backend._worker_lock:
            backend._ensure_worker()
    diag = backend.runtime_diagnostics()
    assert backend.supports_stream_context is False
    assert diag["supports_stream_context"] is False
    assert diag["validated_ready"] == {}

    # Launch exception also leaves capability False and validated_ready empty.
    with pytest.raises(OSError, match="spawn failed"):
        with backend._worker_lock:
            backend._ensure_worker()
    assert backend.supports_stream_context is False
    assert backend.runtime_diagnostics()["validated_ready"] == {}

    # Live-but-failed worker clears both supports_stream_context and validated_ready.
    wio_live = _FakeWorkerIO()
    live_be = _make_backend(
        TRTEdgeLLMASRConfig(stream_mode="worker"),
        worker_io=wio_live,
        supports_stream_context=True,
    )
    live_be._worker_ready_meta = {"event": "ready", "supports_stream_context": True}
    assert live_be.supports_stream_context is True
    assert live_be.runtime_diagnostics()["validated_ready"]["supports_stream_context"] is True
    live_be._clear_worker_if_current(live_be._worker, wio_live, reason="broken pipe")
    assert live_be._worker_failed is True
    assert live_be.supports_stream_context is False
    live_diag = live_be.runtime_diagnostics()
    assert live_diag["supports_stream_context"] is False
    assert live_diag["validated_ready"] == {}


def test_failed_workerio_init_never_pairs_new_capability_with_retired_transport(
    monkeypatch,
):
    """If WorkerIO() raises after a valid replacement handshake, the retired
    transport must NOT remain installed and no capability may be advertised."""
    procs: list[_FakePopen] = []
    wios: list[_FakeWorkerIO] = []
    launch_n = {"n": 0}

    def fake_popen(cmd, **kwargs):
        launch_n["n"] += 1
        proc = _FakePopen(
            {"event": "ready", "supports_stream_context": True},
            pid=6000 + launch_n["n"],
        )
        procs.append(proc)
        return proc

    class _FlakyWorkerIO(_FakeWorkerIO):
        def __init__(self, worker, **_kwargs):
            if launch_n["n"] == 2:
                raise RuntimeError("reader thread start failed")
            super().__init__()
            self.worker = worker
            wios.append(self)

        def close(self):
            pass

    monkeypatch.setattr(asr_mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(asr_mod, "WorkerIO", _FlakyWorkerIO)

    backend = TRTEdgeLLMASRBackend(
        TRTEdgeLLMASRConfig(stream_mode="worker", worker_binary="fake-worker")
    )
    backend._ready = True
    with backend._worker_lock:
        backend._ensure_worker()
    assert backend.supports_stream_context is True
    assert len(wios) == 1

    # Worker #1 dies while idle; replacement #2 succeeds handshake but WorkerIO raises.
    procs[0]._returncode = 1
    with pytest.raises(RuntimeError, match="reader thread start failed"):
        backend.create_stream(language="zh", stream_options={"context": "hot"})

    assert backend._wio is None
    assert backend.supports_stream_context is False
    diag = backend.runtime_diagnostics()
    assert diag["supports_stream_context"] is False
    assert diag["validated_ready"] == {}
    # Retired WorkerIO #1 must never have received the new stream's begin request.
    assert wios[0].requests == []


def test_workerio_init_and_teardown_thread_exhaustion_cleans_up_and_preserves_error(
    monkeypatch, tmp_path
):
    """Consecutive Thread.start() failures in WorkerIO init and teardown must
    escalate to terminate(), leave no pending drain/stdin entries, preserve the
    original WorkerIO error, and reject preload() retries against a live survivor."""
    import subprocess as _subprocess

    class _StubbornPopen(_FakePopen):
        def __init__(self, ready_payload: dict, *, pid: int, survive_terminate: bool):
            super().__init__(ready_payload, pid=pid)
            self._survive_terminate = survive_terminate
            self.events: list[str] = []

        def terminate(self):
            self.events.append("terminate")
            if not self._survive_terminate:
                self._returncode = -15

        def wait(self, timeout=None):
            self.events.append("wait")
            if self._returncode is not None:
                return self._returncode
            raise _subprocess.TimeoutExpired(cmd="fake-worker", timeout=timeout or 0.0)

    orig_start = threading.Thread.start

    def fail_workerio_and_teardown_threads(self):
        if self.name in (
            "worker-io-stdout",
            "asr-worker-teardown-drain-stdout",
            "asr-worker-teardown-drain-stderr",
            "asr-owned-stdin-close",
        ):
            raise RuntimeError(f"cannot start {self.name}")
        return orig_start(self)

    monkeypatch.setattr(threading.Thread, "start", fail_workerio_and_teardown_threads)

    # Case 1: Child ignores EOF wait -> escalates to terminate() -> exits cleanly.
    procs_exit: list[_StubbornPopen] = []

    def fake_popen_exit(cmd, **kwargs):
        proc = _StubbornPopen(
            {"event": "ready", "supports_stream_context": True},
            pid=7001,
            survive_terminate=False,
        )
        procs_exit.append(proc)
        return proc

    monkeypatch.setattr(asr_mod.subprocess, "Popen", fake_popen_exit)
    be_exit = TRTEdgeLLMASRBackend(
        TRTEdgeLLMASRConfig(stream_mode="worker", worker_binary="fake-worker")
    )
    be_exit._ready = True
    with pytest.raises(RuntimeError, match="cannot start worker-io-stdout"):
        with be_exit._worker_lock:
            be_exit._ensure_worker()

    assert procs_exit[0].events == ["wait", "terminate", "wait"]
    assert procs_exit[0].poll() == -15
    assert be_exit._ready is False
    assert be_exit._worker is None
    assert be_exit._wio is None
    assert be_exit._worker_failed is False
    assert be_exit.supports_stream_context is False
    assert be_exit._stdout_drain_pending == {}
    assert be_exit._stdin_close_pending == {}
    assert be_exit.runtime_diagnostics()["validated_ready"] == {}

    # Case 2: Child survives terminate() -> stays owned fail-closed; retrying
    # preload() must reject without restoring readiness or spawning a 2nd process.
    worker_bin = tmp_path / "qwen3_asr_worker"
    plugin = tmp_path / "plugin.so"
    engine_dir = tmp_path / "llm"
    audio_dir = tmp_path / "audio_enc"
    (audio_dir / "audio").mkdir(parents=True)
    engine_dir.mkdir(parents=True)
    worker_bin.write_text("", encoding="utf-8")
    plugin.write_text("", encoding="utf-8")
    (engine_dir / "config.json").write_text("{}", encoding="utf-8")
    (engine_dir / "llm.engine").write_text("", encoding="utf-8")
    (audio_dir / "audio" / "config.json").write_text("{}", encoding="utf-8")
    (audio_dir / "audio" / "audio_encoder.engine").write_text("", encoding="utf-8")

    procs_survive: list[_StubbornPopen] = []

    def fake_popen_survive(cmd, **kwargs):
        proc = _StubbornPopen(
            {"event": "ready", "supports_stream_context": True},
            pid=7100 + len(procs_survive) + 1,
            survive_terminate=True,
        )
        procs_survive.append(proc)
        return proc

    monkeypatch.setattr(asr_mod.subprocess, "Popen", fake_popen_survive)
    be_survive = TRTEdgeLLMASRBackend(
        TRTEdgeLLMASRConfig(
            worker_binary=str(worker_bin),
            plugin_path=str(plugin),
            engine_dir=str(engine_dir),
            audio_encoder_dir=str(audio_dir),
            stream_mode="worker",
            request_audio_wav=True,
            worker_warmup=False,
        )
    )
    with pytest.raises(RuntimeError, match="cannot start worker-io-stdout"):
        be_survive.preload()

    assert len(procs_survive) == 1
    assert procs_survive[0].events == ["wait", "terminate", "wait"]
    assert procs_survive[0].poll() is None
    assert be_survive.is_ready() is False
    assert be_survive._worker is procs_survive[0]
    assert be_survive._wio is None
    assert be_survive._worker_failed is True
    assert be_survive.supports_stream_context is False
    assert be_survive._stdout_drain_pending == {}
    assert be_survive._stdin_close_pending == {}

    # Retrying preload() against the live failed survivor must fail closed and
    # must NOT spawn a second worker or restore is_ready().
    with pytest.raises(RuntimeError, match="ASR worker unavailable after preload"):
        be_survive.preload()
    assert len(procs_survive) == 1
    assert be_survive.is_ready() is False
    assert be_survive._worker is procs_survive[0]
    assert be_survive._worker_failed is True
    assert be_survive.supports_stream_context is False


def test_runtime_diagnostics_is_coherent_across_concurrent_replacement(monkeypatch):
    """runtime_diagnostics() must never mix worker_pid/alive/capability from one
    worker generation with validated_ready or IFB health/traces from another,
    and delayed telemetry from a retired WorkerIO must be ignored."""
    procs, wios = _install_scripted_worker_factory(
        monkeypatch,
        [
            {"event": "ready"},  # Worker #1 (pid 5001, unsupported)
            {"event": "ready", "supports_stream_context": True},  # Worker #2 (pid 5002)
        ],
    )
    backend = TRTEdgeLLMASRBackend(
        TRTEdgeLLMASRConfig(stream_mode="worker", worker_binary="fake-worker")
    )
    backend._ready = True
    with backend._worker_lock:
        backend._ensure_worker()
    assert procs[0].pid == 5001
    wios[0].telemetry_callback({"type": "asr_ifb_health", "source_pid": 5001})
    wios[0].telemetry_callback({"type": "asr_ifb_trace", "source_pid": 5001})

    # Pause inside procs[0].poll() while a second thread attempts replacement.
    poll_entered = threading.Event()
    release_poll = threading.Event()
    orig_poll = procs[0].poll

    def blocking_poll():
        if procs[0]._returncode is not None and not poll_entered.is_set():
            poll_entered.set()
            release_poll.wait(timeout=2.0)
        return orig_poll()

    procs[0]._returncode = 1
    procs[0].poll = blocking_poll

    diag_box: dict = {}

    def reader():
        diag_box["diag"] = backend.runtime_diagnostics()

    def replacer():
        with backend._worker_lock:
            backend._ensure_worker()
        wios[1].telemetry_callback({"type": "asr_ifb_health", "source_pid": 5002})
        wios[1].telemetry_callback({"type": "asr_ifb_trace", "source_pid": 5002})

    t_diag = threading.Thread(target=reader)
    t_diag.start()
    assert poll_entered.wait(timeout=2.0)

    t_replace = threading.Thread(target=replacer)
    t_replace.start()
    time.sleep(0.05)
    release_poll.set()
    t_diag.join(timeout=2.0)
    t_replace.join(timeout=2.0)

    diag = diag_box["diag"]
    # Snapshot must describe a single coherent worker generation across ALL fields.
    if diag["worker_pid"] == 5001:
        assert diag["worker_alive"] is False
        assert diag["supports_stream_context"] is False
        assert diag["validated_ready"] == {}
        assert diag["latest_asr_ifb_health"] is None
        assert diag["asr_ifb_traces"] == []
    else:
        assert diag["worker_pid"] == 5002
        assert diag["worker_alive"] is True
        assert diag["supports_stream_context"] is True
        assert diag["validated_ready"]["supports_stream_context"] is True
        if diag["latest_asr_ifb_health"] is not None:
            assert diag["latest_asr_ifb_health"]["source_pid"] == 5002

    # Delayed telemetry from retired Worker #1 must NOT contaminate Worker #2.
    wios[0].telemetry_callback({"type": "asr_ifb_health", "source_pid": 5001})
    wios[0].telemetry_callback({"type": "asr_ifb_trace", "source_pid": 5001})
    diag_after = backend.runtime_diagnostics()
    assert diag_after["worker_pid"] == 5002
    assert diag_after["latest_asr_ifb_health"]["source_pid"] == 5002
    assert all(t["source_pid"] == 5002 for t in diag_after["asr_ifb_traces"])


def test_preload_readiness_publication_is_atomic_with_worker_failure(
    monkeypatch, tmp_path
):
    """preload() MUST publish _ready=True while holding _worker_lock so a
    concurrent _clear_worker_if_current() cannot be overwritten back to ready=True."""
    worker_bin = tmp_path / "qwen3_asr_worker"
    plugin = tmp_path / "plugin.so"
    engine_dir = tmp_path / "llm"
    audio_dir = tmp_path / "audio_enc"
    (audio_dir / "audio").mkdir(parents=True)
    engine_dir.mkdir(parents=True)
    worker_bin.write_text("", encoding="utf-8")
    plugin.write_text("", encoding="utf-8")
    (engine_dir / "config.json").write_text("{}", encoding="utf-8")
    (engine_dir / "llm.engine").write_text("", encoding="utf-8")
    (audio_dir / "audio" / "config.json").write_text("{}", encoding="utf-8")
    (audio_dir / "audio" / "audio_encoder.engine").write_text("", encoding="utf-8")

    procs, wios = _install_scripted_worker_factory(
        monkeypatch,
        [{"event": "ready", "supports_stream_context": True}],
    )
    backend = TRTEdgeLLMASRBackend(
        TRTEdgeLLMASRConfig(
            worker_binary=str(worker_bin),
            plugin_path=str(plugin),
            engine_dir=str(engine_dir),
            audio_encoder_dir=str(audio_dir),
            stream_mode="worker",
            request_audio_wav=True,
            worker_warmup=False,
        )
    )

    # Instrument _worker_lock to deterministically assert that _ready is ALREADY
    # True at the exact moment preload() releases _worker_lock (fails 100%
    # deterministically if _ready = True is ever moved outside the lock).
    real_lock = backend._worker_lock
    ready_on_release: list[bool] = []

    class _CheckingLock:
        def acquire(self, *args, **kwargs):
            return real_lock.acquire(*args, **kwargs)

        def release(self):
            ready_on_release.append(backend._ready)
            return real_lock.release()

        def __enter__(self):
            real_lock.acquire()
            return self

        def __exit__(self, exc_type, exc, tb):
            self.release()
            return False

    backend._worker_lock = _CheckingLock()  # type: ignore[assignment]
    backend.preload()
    assert backend.is_ready() is True
    assert ready_on_release == [True]

    # Also exercise deterministic concurrent failure right after preload validation:
    # hold inside the release hook until the failure thread is blocked on the
    # lock, then let failure run and assert final state is fail-closed.
    backend._ready = False
    ready_on_release.clear()
    errors: list[BaseException] = []

    def run_preload():
        try:
            backend.preload()
        except BaseException as exc:
            errors.append(exc)

    def run_fail():
        try:
            backend._clear_worker_if_current(
                procs[0], wios[0], reason="concurrent broken pipe"
            )
        except BaseException as exc:
            errors.append(exc)

    poll_hit = threading.Event()
    release_poll = threading.Event()
    orig_poll = procs[0].poll
    poll_count = {"n": 0}

    def intercepted_poll():
        poll_count["n"] += 1
        if poll_count["n"] == 2 and not poll_hit.is_set():
            poll_hit.set()
            release_poll.wait(timeout=2.0)
        return orig_poll()

    procs[0].poll = intercepted_poll
    t_preload = threading.Thread(target=run_preload)
    t_preload.start()
    assert poll_hit.wait(timeout=2.0)

    t_fail = threading.Thread(target=run_fail)
    t_fail.start()
    release_poll.set()
    t_preload.join(timeout=2.0)
    t_fail.join(timeout=2.0)

    assert not t_preload.is_alive()
    assert not t_fail.is_alive()
    assert errors == []
    # Preload released _worker_lock with _ready already True; failure then
    # transitioned atomically to _worker_failed=True, _ready=False.
    assert ready_on_release[0] is True
    assert backend._worker_failed is True
    assert backend.is_ready() is False
    assert backend.supports_stream_context is False


@pytest.mark.parametrize("failure_mode", ["stderr_thread", "stdout_readline"])
@pytest.mark.parametrize("survive_terminate", [False, True])
def test_post_spawn_stderr_and_readline_failures_run_fail_closed_cleanup(
    monkeypatch, failure_mode, survive_terminate
):
    """Post-spawn failures (stderr drainer Thread.start or stdout.readline decode
    error) must run bounded cleanup, clear stale readiness, preserve the original
    error, and retain/clear ownership accurately for both exit and survivor cases."""
    import subprocess as _subprocess

    class _PostSpawnPopen(_FakePopen):
        def __init__(self, pid: int):
            super().__init__({"event": "ready", "supports_stream_context": True}, pid=pid)
            self.events: list[str] = []
            if failure_mode == "stdout_readline":
                self.stdout = SimpleNamespace(
                    closed=False,
                    readline=self._boom_readline,
                    __iter__=lambda _self: iter(()),
                )

        def _boom_readline(self):
            raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")

        def terminate(self):
            self.events.append("terminate")
            if not survive_terminate:
                self._returncode = -15

        def wait(self, timeout=None):
            self.events.append("wait")
            if self._returncode is not None:
                return self._returncode
            raise _subprocess.TimeoutExpired(cmd="fake-worker", timeout=timeout or 0.0)

    procs: list[_PostSpawnPopen] = []

    def fake_popen(cmd, **kwargs):
        proc = _PostSpawnPopen(pid=7200 + len(procs) + 1)
        procs.append(proc)
        return proc

    orig_start = threading.Thread.start
    started_helpers: list[threading.Thread] = []

    def intercept_thread_start(self):
        if failure_mode == "stderr_thread" and self.name in (
            "trt-edgellm-asr-stderr",
            "asr-worker-teardown-drain-stdout",
            "asr-worker-teardown-drain-stderr",
            "asr-owned-stdin-close",
        ):
            raise RuntimeError(f"cannot start {self.name}")
        res = orig_start(self)
        if self.name in (
            "trt-edgellm-asr-stderr",
            "asr-worker-teardown-drain-stdout",
            "asr-worker-teardown-drain-stderr",
            "asr-owned-stdin-close",
        ):
            started_helpers.append(self)
        return res

    monkeypatch.setattr(asr_mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(threading.Thread, "start", intercept_thread_start)

    backend = TRTEdgeLLMASRBackend(
        TRTEdgeLLMASRConfig(stream_mode="worker", worker_binary="fake-worker")
    )
    backend._ready = True
    backend._supports_stream_context = True

    expected_exc = RuntimeError if failure_mode == "stderr_thread" else UnicodeDecodeError
    with pytest.raises(expected_exc):
        with backend._worker_lock:
            backend._ensure_worker()

    # Wait deterministically for any successfully launched asynchronous helper
    # threads before verifying pending-map cleanup; when thread startup itself
    # failed (stderr_thread), started_helpers is empty and maps must be empty
    # immediately.
    for helper in started_helpers:
        helper.join(timeout=2.0)
        assert not helper.is_alive()

    assert procs[0].events == ["wait", "terminate", "wait"]
    assert backend._ready is False
    assert backend._wio is None
    assert backend.supports_stream_context is False
    assert backend.runtime_diagnostics()["validated_ready"] == {}
    assert backend._stdout_drain_pending == {}
    assert backend._stderr_drain_pending == {}
    assert backend._stdin_close_pending == {}
    if survive_terminate:
        assert backend._worker is procs[0]
        assert backend._worker_failed is True
    else:
        assert backend._worker is None
        assert backend._worker_failed is False


def test_surviving_worker_fallback_stderr_drain_keeps_single_reader_across_restarts(
    monkeypatch,
):
    """When only initial trt-edgellm-asr-stderr fails and fallback teardown
    stderr drainage succeeds against a surviving worker, repeated restart
    attempts must NOT spawn duplicate stderr reader threads."""
    import subprocess as _subprocess

    release_stderr = threading.Event()
    stderr_entered = threading.Event()

    class _BlockingStderr:
        closed = False

        def __iter__(self):
            stderr_entered.set()
            release_stderr.wait(timeout=2.0)
            return iter(())

    class _SurvivingPopen(_FakePopen):
        def __init__(self, pid: int):
            super().__init__({"event": "ready", "supports_stream_context": True}, pid=pid)
            self.stderr = _BlockingStderr()

        def terminate(self):
            pass

        def wait(self, timeout=None):
            raise _subprocess.TimeoutExpired(cmd="fake-worker", timeout=timeout or 0.0)

    proc = _SurvivingPopen(pid=7301)
    monkeypatch.setattr(asr_mod.subprocess, "Popen", lambda cmd, **kw: proc)

    orig_start = threading.Thread.start
    stderr_drainers: list[threading.Thread] = []

    def fail_only_initial_stderr(self):
        if self.name == "trt-edgellm-asr-stderr":
            raise RuntimeError("initial stderr thread failed")
        if self.name == "asr-worker-teardown-drain-stderr":
            stderr_drainers.append(self)
        return orig_start(self)

    monkeypatch.setattr(threading.Thread, "start", fail_only_initial_stderr)

    backend = TRTEdgeLLMASRBackend(
        TRTEdgeLLMASRConfig(stream_mode="worker", worker_binary="fake-worker")
    )
    # Keep teardown fast so repeated restarts complete in milliseconds.
    orig_shutdown = backend._shutdown_owned_worker
    monkeypatch.setattr(
        backend,
        "_shutdown_owned_worker",
        lambda worker, **kw: orig_shutdown(
            worker,
            deadline_monotonic=time.monotonic() + 0.05,
            stdout_has_reader=kw.get("stdout_has_reader", False),
        ),
    )

    try:
        with pytest.raises(RuntimeError, match="initial stderr thread failed"):
            with backend._worker_lock:
                backend._ensure_worker()
        assert stderr_entered.wait(timeout=2.0)
        assert len(stderr_drainers) == 1
        assert stderr_drainers[0].is_alive()

        # Two subsequent restart attempts against the same live survivor must
        # reuse the single active fallback stderr drainer (no duplicates).
        for _ in range(2):
            with pytest.raises(RuntimeError, match="survived"):
                backend.restart_worker()

        assert len(stderr_drainers) == 1
        assert stderr_drainers[0].is_alive()
        assert len(backend._stderr_drain_pending) == 1
    finally:
        release_stderr.set()
        for t in stderr_drainers:
            t.join(timeout=2.0)

    assert backend._stderr_drain_pending == {}


def test_wio_close_thread_exhaustion_clears_pending_and_completes_restart(monkeypatch):
    """If asr-restart-wio-close thread fails to start, _wio_close_pending is
    cleaned up and restart_worker() still proceeds to bounded shutdown."""
    procs, wios = _install_scripted_worker_factory(
        monkeypatch, [{"event": "ready", "supports_stream_context": True}]
    )
    backend = TRTEdgeLLMASRBackend(
        TRTEdgeLLMASRConfig(stream_mode="worker", worker_binary="fake-worker")
    )
    backend._ready = True
    with backend._worker_lock:
        backend._ensure_worker()

    orig_start = threading.Thread.start

    def fail_wio_close_thread(self):
        if self.name == "asr-restart-wio-close":
            raise RuntimeError("cannot start asr-restart-wio-close")
        return orig_start(self)

    monkeypatch.setattr(threading.Thread, "start", fail_wio_close_thread)
    backend.restart_worker()

    assert backend._worker is None
    assert backend._wio is None
    assert backend._wio_close_pending == {}
    assert backend.supports_stream_context is False
    assert procs[0].poll() == 0


def test_owns_resources_contract_preserved():
    assert _TRTEdgeLLMAccumulatingASRStream.OWNS_RESOURCES is False
    assert _TRTEdgeLLMStreamingASRStream.OWNS_RESOURCES is True
    assert _TRTEdgeLLMStreamingASRStream.close is not ASRStream.close
