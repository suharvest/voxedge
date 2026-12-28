"""PR #143 parity regression tests for voxedge.

Covers:
  1. LowLatencyTTSBuffer first-clause rules (CJK 6/22/22, Latin 12/24/40,
     steady restore, leading punct strip, pure punct not consuming first
     clause, strict max_chars bound, flush/reset re-arm, toggle/overrides).
  2. ConversationEngine tts_buffer_options passthrough + _SentenceBuffer.reset.
  3. Monotonic tts_epoch + queued _TTS_FLUSH sentinel (no flush coalescing,
     stale dequeued sentence/flush drop on abort, buffer reset no-bleed,
     atomic _send_lock epoch re-check).
  4. Independent Realtime V2 response cancellation on CLIENT_ABORT / VAD
     barge-in (including keep_asr preservation and fresh next response_id).
  5. _RKASRStreamAdapter & RKASRBackend forwarding of abort_partial_decode,
     allow_frontend_eou_finalize, frontend_eou_min_audio_s with safe
     degradation and _UnloadRaceError preservation.
"""
from __future__ import annotations

import asyncio
import json
import threading
from typing import Any, Iterator, Optional

import numpy as np
import pytest

from voxedge.backends.base import TTSBackend, TTSCapability
from voxedge.backends.mock import MockASR, MockTTS, MockVAD
from voxedge.backends.rk.asr import (
    RKASRBackend,
    _RKASRStreamAdapter,
    _UnloadRaceError,
)
from voxedge.engine import ConversationEngine
from voxedge.engine.conversation import Session, _SentenceBuffer
from voxedge.engine.tts_buffer import LowLatencyTTSBuffer
from voxedge.transport import InProcessTransport, WebSocketTransport


def run_async(coro_fn):
    def wrapper():
        asyncio.run(coro_fn())

    wrapper.__name__ = coro_fn.__name__
    return wrapper


# ═══════════════════════════════════════════════════════════════════════
# 1. LowLatencyTTSBuffer PR #143 parity
# ═══════════════════════════════════════════════════════════════════════


def test_low_latency_buffer_first_clause_cjk_steady_restore_and_reset():
    # Soft comma >= 6 splits first clause; chunk 2 restores steady 15/24/40.
    buf = LowLatencyTTSBuffer(language="zh")
    out = [
        c
        for ch in "从前有个小狐狸，它特别喜欢，收集各种小玩意儿。"
        for c in buf.add(ch)
    ]
    assert out == ["从前有个小狐狸，", "它特别喜欢，收集各种小玩意儿。"]
    assert list(buf.flush()) == []

    # No-punct waits past 15 chars (no mid-word cut), cuts strictly at 22nd char.
    buf2 = LowLatencyTTSBuffer(language="zh")
    text_21 = "今天北京的天气非常晴朗适合去公园散步晒太阳"
    assert [c for ch in text_21 for c in buf2.add(ch)] == []
    assert list(buf2.add("呀")) == [text_21 + "呀"]
    assert list(buf2.flush()) == []

    # Short early comma (<6) waits; flush and reset both re-arm first clause.
    buf3 = LowLatencyTTSBuffer(language="zh")
    assert list(buf3.add("好的，")) == []
    assert list(buf3.add("我现在立刻去帮你检查一下")) == []
    assert list(buf3.add("客厅里的设备，")) == ["好的，我现在立刻去帮你检查一下客厅里的设备，"]
    assert list(buf3.flush()) == []
    # Re-armed after flush
    assert list(buf3.add("明天也会晴朗，")) == ["明天也会晴朗，"]
    assert list(buf3.add("准备去")) == []
    buf3.reset()
    assert buf3.is_empty()
    # Re-armed after reset
    assert list(buf3.add("好的没问题，")) == ["好的没问题，"]


def test_low_latency_buffer_leading_punct_pure_punct_and_max_chars_bound():
    # Pure punctuation must not emit or consume the first-clause slot.
    buf = LowLatencyTTSBuffer(language="zh")
    assert list(buf.add("，，，，，，")) == []
    assert list(buf.add("今天天气不错，")) == ["今天天气不错，"]
    assert list(buf.flush()) == []

    # Leading stray punctuation must not distort short or first-clause split.
    b_lead = LowLatencyTTSBuffer(language="zh")
    assert list(b_lead.add("。你好，世界")) == []
    assert list(b_lead.flush()) == ["你好，世界"]

    b_lead2 = LowLatencyTTSBuffer(language="zh")
    assert list(b_lead2.add("。今天天气不错，")) == ["今天天气不错，"]
    assert list(b_lead2.flush()) == []

    # Punctuation-only tail after length cut dropped.
    b_tail = LowLatencyTTSBuffer(language="zh", min_chars=4, target_chars=6, max_chars=6)
    assert list(b_tail.add("这是六个汉字")) == ["这是六个汉字"]
    assert list(b_tail.add("。")) == []
    assert list(b_tail.flush()) == []

    # Single batch with distant soft/hard punct must strictly obey max_chars.
    for long_txt in (
        "这是一段超过二十二个字并且中间完全没有任何标点直到最后才有逗号的文本，",
        "这是一段超过二十二个字并且中间完全没有任何标点直到最后才有句号的文本。",
    ):
        b3 = LowLatencyTTSBuffer(language="zh")
        chunks = list(b3.add(long_txt)) + list(b3.flush())
        assert len(chunks[0]) <= 22
        assert "".join(chunks) == long_txt


def test_low_latency_buffer_latin_toggle_and_constructor_overrides():
    # Latin first-clause defaults: 12 / 24 / 40, steady 24 / 48 / 80
    latin = LowLatencyTTSBuffer(language="en")
    assert (latin.first_min_chars, latin.first_target_chars, latin.first_max_chars) == (12, 24, 40)
    assert (latin.min_chars, latin.target_chars, latin.max_chars) == (24, 48, 80)
    assert list(latin.add("Good morning, ")) == ["Good morning,"]
    # Chunk 2 uses steady min_chars=24 so short comma doesn't split early.
    assert list(latin.add("short clause, ")) == []

    # Toggle off via first_clause_enabled=False
    off = LowLatencyTTSBuffer(language="zh", first_clause_enabled=False)
    t = "从前有个小狐狸，它特别喜欢收集各种小玩意儿。"
    assert [c for ch in t for c in off.add(ch)] == [t]

    # Explicit steady params without explicit first params disables first-clause tightening
    explicit_steady = LowLatencyTTSBuffer(
        language="zh", min_chars=15, target_chars=24, max_chars=40
    )
    assert explicit_steady.first_clause_enabled is False
    assert [c for ch in t for c in explicit_steady.add(ch)] == [t]

    # Explicit first-clause overrides
    custom = LowLatencyTTSBuffer(
        language="zh",
        first_min_chars=9,
        first_target_chars=24,
        first_max_chars=24,
    )
    assert list(custom.add("从前有个小狐狸，")) == []
    assert list(custom.add("它很可爱，")) == ["从前有个小狐狸，它很可爱，"]


def test_sentence_buffer_reset_and_is_empty():
    sb = _SentenceBuffer()
    assert sb.is_empty()
    assert list(sb.add("未说完的半句话")) == []
    assert not sb.is_empty()
    sb.reset()
    assert sb.is_empty()
    assert list(sb.flush()) == []


def test_sentence_buffer_flush_filters_punctuation_only_tail():
    """Minor 2: _SentenceBuffer.flush() drops punctuation-only remainders."""
    for punct in ("。", "   ...   ", "，，！？；"):
        sb = _SentenceBuffer()
        assert list(sb.add(punct)) == []
        assert list(sb.flush()) == []
        assert sb.is_empty()

    sb_real = _SentenceBuffer()
    assert list(sb_real.add("好")) == []
    assert list(sb_real.flush()) == ["好"]


@pytest.mark.parametrize(
    "bad_opts",
    [
        "not-a-dict",
        {"unknown_key": 10},
        {"first_clause_enabled": "yes"},
        {"first_clause_enabled": 1},
        {"min_chars": 0},
        {"min_chars": -5},
        {"min_chars": True},
        {"min_chars": 3.5},
        {"target_chars": "10"},
        {"max_chars": 0},
        {"first_min_chars": -1},
        {"min_chars": 20, "target_chars": 10},
        {"target_chars": 30, "max_chars": 20},
        {"min_chars": 30, "max_chars": 20},
        {"first_min_chars": 15, "first_target_chars": 10},
        {"first_target_chars": 25, "first_max_chars": 20},
        {"first_min_chars": 25, "first_max_chars": 20},
    ],
)
def test_tts_buffer_options_strict_validation_rejects_invalid_keys_and_values(bad_opts):
    """Minor 1: invalid tts_buffer_options raise ValueError at engine construction."""
    with pytest.raises(ValueError):
        ConversationEngine(
            backends={"tts": MockTTS()},
            low_latency_tts=True,
            tts_buffer_options=bad_opts,
        )


# ═══════════════════════════════════════════════════════════════════════
# 2. ConversationEngine tts_buffer_options passthrough
# ═══════════════════════════════════════════════════════════════════════


class _RecordingTTS(TTSBackend):
    def __init__(self, *, block_on: str | None = None):
        self.spoken: list[str] = []
        self._block_on = block_on
        self.in_synth = threading.Event()
        self.release_synth = threading.Event()

    @property
    def name(self) -> str:
        return "recording-tts"

    @property
    def capabilities(self) -> set:
        return {TTSCapability.STREAMING}

    @property
    def sample_rate(self) -> int:
        return 16000

    def is_ready(self) -> bool:
        return True

    def preload(self) -> None:
        pass

    def synthesize(self, text: str, **kwargs):
        return b"\x00\x00", {"sample_rate": 16000}

    def generate_streaming(
        self,
        text: str,
        *,
        language: Optional[str] = None,
        speaker: Optional[str] = None,
        cancel_token: Optional[Any] = None,
        **kwargs,
    ) -> Iterator[bytes]:
        self.spoken.append(text)
        if self._block_on and self._block_on in text:
            self.in_synth.set()
            if cancel_token is not None:
                cancel_token.wait(timeout=2.0)
            else:
                self.release_synth.wait(timeout=2.0)
            return
        yield b"\x01\x00" * 16


@run_async
async def test_engine_passthrough_tts_buffer_options():
    text = "从前有个小狐狸，它特别喜欢，收集各种小玩意儿。"

    # Default first-clause ON splits first clause at 8 chars (comma >= 6)
    tts_on = _RecordingTTS()
    eng_on = ConversationEngine(
        backends={"tts": tts_on},
        tts_language="zh",
        low_latency_tts=True,
    )
    t_on = InProcessTransport()
    for ch in text:
        await t_on.feed_event({"type": "text", "text": ch})
    await t_on.feed_event({"type": "tts_flush"})
    t_on.end_input()
    await asyncio.wait_for(eng_on.run(t_on), timeout=5.0)
    assert tts_on.spoken == ["从前有个小狐狸，", "它特别喜欢，收集各种小玩意儿。"]

    # Disable first-clause via tts_buffer_options
    tts_off = _RecordingTTS()
    eng_off = ConversationEngine(
        backends={"tts": tts_off},
        tts_language="zh",
        low_latency_tts=True,
        tts_buffer_options={"first_clause_enabled": False},
    )
    t_off = InProcessTransport()
    for ch in text:
        await t_off.feed_event({"type": "text", "text": ch})
    await t_off.feed_event({"type": "tts_flush"})
    t_off.end_input()
    await asyncio.wait_for(eng_off.run(t_off), timeout=5.0)
    assert tts_off.spoken == [text]


# ═══════════════════════════════════════════════════════════════════════
# 3. tts_epoch + queued _TTS_FLUSH + _send_lock + abort anti-bleed
# ═══════════════════════════════════════════════════════════════════════


@run_async
async def test_abort_resets_buffer_drops_stale_dequeued_and_preserves_consecutive_flushes():
    tts = _RecordingTTS()
    engine = ConversationEngine(
        backends={"tts": tts},
        multi_utterance=True,
        tts_language="zh",
        low_latency_tts=True,
    )
    transport = InProcessTransport()
    session = Session(engine, transport)

    # Intercept session._tts.q.get so we pause _TTSChannel.run() right after it
    # dequeues "旧句竞态。" (BEFORE drain starts), then send abort + new turn!
    popped_stale = asyncio.Event()
    release_stale = asyncio.Event()
    orig_q_get = session._tts.q.get

    async def _pausing_q_get():
        res = await orig_q_get()
        if isinstance(res, tuple) and len(res) == 2 and res[1] == "旧句竞态。":
            popped_stale.set()
            await release_stale.wait()
        return res

    session._tts.q.get = _pausing_q_get
    try:
        run_task = asyncio.create_task(session.run())
        await transport.feed_event({"type": "text", "text": "旧句竞态。"})
        await transport.feed_event({"type": "text", "text": "旧回复半句"})
        await transport.feed_event({"type": "tts_flush"})
        await asyncio.wait_for(popped_stale.wait(), timeout=2.0)

        # Abort while "旧句竞态。" is already dequeued and a stale flush is queued!
        await transport.feed_event({"type": "abort"})
        await asyncio.sleep(0.05)
        release_stale.set()
        await asyncio.sleep(0.05)

        # New turn (streamed as tokens) + TWO consecutive flushes (must NOT coalesce!).
        await transport.feed_event({"type": "text", "text": "新回复开始，"})
        await transport.feed_event({"type": "text", "text": "马上就来。"})
        await transport.feed_event({"type": "tts_flush"})
        await transport.feed_event({"type": "tts_flush"})

        events: list[dict] = []
        done_count = 0
        while done_count < 2:
            ev = await asyncio.wait_for(transport.events_out(), timeout=3.0)
            events.append(ev)
            if ev.get("type") == "tts_done":
                done_count += 1

        transport.end_input()
        await asyncio.wait_for(run_task, timeout=3.0)
    finally:
        session._tts.q.get = orig_q_get

    started = [e["sentence"] for e in events if e.get("type") == "tts_started"]
    assert all("旧句竞态" not in s and "旧回复" not in s for s in started), started
    assert started == ["新回复开始，", "马上就来。"]
    assert all("旧句竞态" not in s and "旧回复" not in s for s in tts.spoken)
    per_turn_dones = [
        e for e in events if e.get("type") == "tts_done" and e.get("session_complete") is False
    ]
    assert len(per_turn_dones) == 2


@run_async
async def test_send_lock_rechecks_tts_epoch_and_drops_stale_frames():
    engine = ConversationEngine(backends={"tts": MockTTS()}, multi_utterance=True)
    transport = InProcessTransport()
    session = Session(engine, transport)
    epoch0 = session.state.tts_epoch

    async with session._send_lock:
        ev_task = asyncio.create_task(
            session._send_event({"type": "tts_started", "sentence": "stale"}, tts_epoch=epoch0)
        )
        au_task = asyncio.create_task(
            session._send_audio(b"\x01\x02", tts_epoch=epoch0)
        )
        await asyncio.sleep(0.01)
        # Abort bumps epoch while both sends are blocked on _send_lock
        session.state.tts_epoch += 1

    assert await ev_task is False
    assert await au_task is False
    assert transport.drain_events_nowait() == []
    assert transport.drain_audio_nowait() == []


# ═══════════════════════════════════════════════════════════════════════
# 4. Independent Realtime V2 response cancel + keep_asr
# ═══════════════════════════════════════════════════════════════════════


class _FakeV2Adapter:
    """Minimal RealtimeV2EventAdapter double matching seeed-local-voice's shape."""

    def __init__(self):
        self._seq = 0
        self.active_response_id: Optional[str] = None
        self.active_status = "completed"
        self.active_reason: Optional[str] = None

    def mark_cancelled(self, reason: str = "client_cancelled") -> None:
        if self.active_response_id is not None:
            self.active_status = "cancelled"
            self.active_reason = reason

    def translate(self, payload: dict) -> list[dict]:
        typ = payload.get("type")
        if typ == "tts_started":
            events = []
            if self.active_response_id is None:
                self._seq += 1
                self.active_response_id = f"resp_{self._seq}"
                self.active_status = "completed"
                self.active_reason = None
                events.append({
                    "type": "response.created",
                    "response": {"id": self.active_response_id, "status": "in_progress"},
                })
            events.append({
                "type": "response.output_audio_transcript.delta",
                "response_id": self.active_response_id,
                "delta": payload.get("sentence", ""),
            })
            return events
        if typ == "tts_done":
            if self.active_response_id is None:
                return []
            return self._finish_response()
        return [payload]

    def _finish_response(self) -> list[dict]:
        rid = self.active_response_id
        status = self.active_status
        reason = self.active_reason
        self.active_response_id = None
        self.active_status = "completed"
        self.active_reason = None
        return [{
            "type": "response.done",
            "response": {
                "id": rid,
                "status": status,
                "status_details": (
                    {"type": status, "reason": reason} if status != "completed" else None
                ),
            },
        }]


class _FakeRawWS:
    def __init__(self):
        self.in_q: asyncio.Queue = asyncio.Queue()
        self.sent_json: list[dict] = []
        self.sent_bytes: list[bytes] = []
        self.closed = False

    async def receive(self):
        return await self.in_q.get()

    async def send_json(self, obj):
        self.sent_json.append(obj)

    async def send_bytes(self, data):
        self.sent_bytes.append(data)

    async def close(self, code=None, reason=None):
        self.closed = True


class _FakeV2Proxy:
    """Duck-typed match for seeed-local-voice's _RealtimeV2WebSocketProxy."""

    def __init__(self, ws: _FakeRawWS, adapter: _FakeV2Adapter):
        self._ws = ws
        self._adapter = adapter

    async def receive(self):
        return await self._ws.receive()

    async def send_json(self, payload):
        for ev in self._adapter.translate(payload):
            await self._ws.send_json(ev)

    async def send_bytes(self, data):
        await self._ws.send_bytes(data)

    async def close(self, code=None, reason=None):
        await self._ws.close(code=code, reason=reason)


@run_async
async def test_v2_response_cancel_closes_active_response_independently_and_next_turn_gets_fresh_id():
    tts = _RecordingTTS(block_on="取消我")
    engine = ConversationEngine(
        backends={"tts": tts},
        multi_utterance=True,
        tts_language="zh",
    )
    raw_ws = _FakeRawWS()
    adapter = _FakeV2Adapter()
    proxy = _FakeV2Proxy(raw_ws, adapter)
    transport = WebSocketTransport(proxy)

    run_task = asyncio.create_task(engine.run(transport))

    # Turn 1 enters blocking synth so resp_1 is active.
    await raw_ws.in_q.put({"type": "websocket.receive", "text": json.dumps({"type": "text", "text": "取消我。"})})
    await raw_ws.in_q.put({"type": "websocket.receive", "text": json.dumps({"type": "tts_flush"})})
    assert await asyncio.to_thread(tts.in_synth.wait, 2.0)

    # Send abort (simulating V2 response.cancel). Must emit response.done(cancelled)
    # independently without needing any further turn!
    await raw_ws.in_q.put({"type": "websocket.receive", "text": json.dumps({"type": "abort"})})
    deadline = asyncio.get_event_loop().time() + 2.0
    while not any(
        e.get("type") == "response.done" and e["response"]["status"] == "cancelled"
        for e in raw_ws.sent_json
    ):
        assert asyncio.get_event_loop().time() < deadline, raw_ws.sent_json
        await asyncio.sleep(0.01)

    cancelled_done = [e for e in raw_ws.sent_json if e.get("type") == "response.done"][0]
    assert cancelled_done["response"]["id"] == "resp_1"
    assert cancelled_done["response"]["status"] == "cancelled"
    assert cancelled_done["response"]["status_details"]["reason"] == "client_cancelled"

    # Turn 2 must get a fresh response_id (resp_2) and complete cleanly.
    await raw_ws.in_q.put({"type": "websocket.receive", "text": json.dumps({"type": "text", "text": "新回复。"})})
    await raw_ws.in_q.put({"type": "websocket.receive", "text": json.dumps({"type": "tts_flush"})})
    deadline = asyncio.get_event_loop().time() + 2.0
    while len([e for e in raw_ws.sent_json if e.get("type") == "response.done"]) < 2:
        assert asyncio.get_event_loop().time() < deadline, raw_ws.sent_json
        await asyncio.sleep(0.01)

    await raw_ws.in_q.put({"type": "websocket.disconnect"})
    await asyncio.wait_for(run_task, timeout=3.0)

    dones = [e for e in raw_ws.sent_json if e.get("type") == "response.done"]
    assert dones[1]["response"]["id"] == "resp_2"
    assert dones[1]["response"]["status"] == "completed"


@run_async
async def test_abort_with_keep_asr_cancels_tts_but_preserves_asr_turn():
    engine = ConversationEngine(
        backends={
            "asr": MockASR(transcript="打断继续说"),
            "tts": MockTTS(),
        },
        multi_utterance=True,
    )
    transport = InProcessTransport()
    session = Session(engine, transport)
    run_task = asyncio.create_task(session.run())

    # Open an ASR turn with audio
    pcm = (np.ones(512, dtype=np.int16) * 4000).tobytes()
    await transport.feed_audio(pcm)
    await asyncio.sleep(0.05)
    assert session.state.asr_active is True

    # Abort with keep_asr=True: TTS epoch bumps, ASR stays active
    epoch_before = session.state.tts_epoch
    await transport.feed_event({"type": "abort", "keep_asr": True})
    await asyncio.sleep(0.05)
    assert session.state.tts_epoch > epoch_before
    assert session.state.asr_active is True

    # Plain abort (no keep_asr): ASR is cancelled and deactivated
    await transport.feed_event({"type": "abort"})
    await asyncio.sleep(0.05)
    assert session.state.asr_active is False

    transport.end_input()
    await asyncio.wait_for(run_task, timeout=3.0)


# ═══════════════════════════════════════════════════════════════════════
# 5. _RKASRStreamAdapter & RKASRBackend forwarding + unload protection
# ═══════════════════════════════════════════════════════════════════════


def test_rk_asr_adapter_forwards_qwen3_capabilities_and_protects_unload():
    class _RichInnerStream:
        immediate_client_eos_cancel_safe = True
        prefer_backend_endpoint_vad = True
        allow_frontend_eou_finalize = True
        frontend_eou_min_audio_s = 2.5

        def __init__(self):
            self.aborted = 0

        def abort_partial_decode(self):
            self.aborted += 1

        def prepare_finalize(self):
            pass

        def cancel_and_finalize(self):
            pass

        def get_partial(self):
            return "", False

        def accept_waveform(self, sr, samples):
            pass

        def finalize(self):
            return "ok", "zh"

    class _MinimalInnerStream:
        def accept_waveform(self, sr, samples):
            pass

        def finalize(self):
            return "ok"

    backend = RKASRBackend()
    inner_be = type(
        "_InnerBE",
        (),
        {
            "prefer_backend_endpoint_vad": True,
            "allow_frontend_eou_finalize": True,
            "frontend_eou_min_audio_s": 2.5,
        },
    )()
    backend._inner = inner_be
    assert backend.prefer_backend_endpoint_vad is True
    assert backend.allow_frontend_eou_finalize is True
    assert backend.frontend_eou_min_audio_s == 2.5

    rich = _RichInnerStream()
    adapter = _RKASRStreamAdapter(rich, backend, language="zh")
    assert adapter.immediate_client_eos_cancel_safe is True
    assert adapter.prefer_backend_endpoint_vad is True
    assert adapter.allow_frontend_eou_finalize is True
    assert adapter.frontend_eou_min_audio_s == 2.5
    adapter.abort_partial_decode()
    assert rich.aborted == 1

    # Unload race protection preserved
    adapter._inner = None
    with pytest.raises(_UnloadRaceError):
        adapter.abort_partial_decode()

    # Safe degradation when inner stream/backend omits optional capabilities
    backend._inner = None
    assert backend.allow_frontend_eou_finalize is False
    assert backend.frontend_eou_min_audio_s == 0.0

    minimal_adapter = _RKASRStreamAdapter(_MinimalInnerStream(), backend, language="zh")
    assert minimal_adapter.allow_frontend_eou_finalize is False
    assert minimal_adapter.frontend_eou_min_audio_s == 0.0
    minimal_adapter.abort_partial_decode()  # safe no-op


# ═══════════════════════════════════════════════════════════════════════
# 6. Codex blind-review regression tests (Majors 1–4)
# ═══════════════════════════════════════════════════════════════════════


@run_async
async def test_ordinary_flush_does_not_exit_before_eof_and_preserves_second_sentence():
    """Major 1: `句1 -> flush -> 句2 -> flush -> end_input()` must emit BOTH
    sentences and BOTH turn tts_done events before _TTS_EOF terminates the loop."""
    for multi in (True, False):
        tts = _RecordingTTS()
        engine = ConversationEngine(
            backends={"tts": tts},
            multi_utterance=multi,
            tts_language="zh",
        )
        transport = InProcessTransport()
        await transport.feed_event({"type": "text", "text": "第一句话。"})
        await transport.feed_event({"type": "tts_flush"})
        await transport.feed_event({"type": "text", "text": "第二句话。"})
        await transport.feed_event({"type": "tts_flush"})
        transport.end_input()

        await asyncio.wait_for(engine.run(transport), timeout=5.0)
        events = transport.drain_events_nowait()

        started = [e["sentence"] for e in events if e.get("type") == "tts_started"]
        assert started == ["第一句话。", "第二句话。"], (multi, started)
        assert tts.spoken == ["第一句话。", "第二句话。"], (multi, tts.spoken)
        dones = [e for e in events if e.get("type") == "tts_done"]
        if multi:
            per_turn = [e for e in dones if e.get("session_complete") is False]
            final = [e for e in dones if e.get("session_complete") is True]
            assert len(per_turn) == 2, dones
            assert len(final) == 1, dones
        else:
            assert len(dones) == 2, dones


@run_async
async def test_tts_channel_run_propagates_parent_task_cancellation():
    """Major 2: cancelling the _TTSChannel.run() parent task while a sentence
    is actively synthesizing must propagate CancelledError immediately instead
    of swallowing it and hanging."""
    tts = _RecordingTTS(block_on="慢句子")
    engine = ConversationEngine(backends={"tts": tts}, multi_utterance=True)
    transport = InProcessTransport()
    session = Session(engine, transport)

    run_task = asyncio.create_task(session._tts.run())
    await session._tts.enqueue_text("慢句子。")
    assert await asyncio.to_thread(tts.in_synth.wait, 2.0)

    run_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(run_task, timeout=2.0)
    assert session.state.current_tts_task is None
    assert session.state.current_tts_stop is None


@run_async
async def test_plain_llm_producer_binds_turn_epoch_and_drops_post_abort_tokens():
    """Major 3: no-tool LLM producer snapshots turn_epoch at turn start; if an
    abort advances state.tts_epoch mid-stream, later LLM tokens and its final
    flush are dropped and never pollute the TTS buffer or queue."""
    from voxedge.backends.base import LLMBackend, LLMEvent

    yielded_first = asyncio.Event()
    release_second = asyncio.Event()

    class _StreamingLLM(LLMBackend):
        @property
        def name(self) -> str:
            return "streaming-llm"

        async def stream(self, messages, **kw):  # pragma: no cover
            if False:
                yield ""

        async def stream_events(self, messages, **kw):
            yield LLMEvent(kind="text", text="前半句")
            yielded_first.set()
            await release_second.wait()
            yield LLMEvent(kind="text", text="，不应该出现的后半句。")
            yield LLMEvent(kind="finish", finish_reason="stop")

    tts = _RecordingTTS()
    engine = ConversationEngine(
        backends={"llm": _StreamingLLM(), "tts": tts},
        multi_utterance=True,
        tts_language="zh",
        low_latency_tts=True,
    )
    transport = InProcessTransport()
    session = Session(engine, transport)

    resp_task = asyncio.create_task(session._run_response("你好"))
    await asyncio.wait_for(yielded_first.wait(), timeout=2.0)

    # Barge-in / abort mid-stream
    await session._bargein_tts()
    epoch_after_abort = session.state.tts_epoch

    # Now let the old LLM continue emitting and finish
    release_second.set()
    await asyncio.wait_for(resp_task, timeout=2.0)

    # Old producer must have dropped all post-abort tokens and its flush!
    assert session.state.tts_epoch == epoch_after_abort
    assert session._tts.q.empty(), "post-abort LLM tokens/flush leaked into tts.q"
    assert session._tts.buffer is not None and session._tts.buffer.is_empty()
    assert tts.spoken == []


@run_async
async def test_close_with_active_asr_stamps_endpoint_and_emits_final_without_timeout():
    """Major 4: when input closes while an ASR utterance is still active
    (without VAD speech_end or client asr_eos), Session.run() stamps a close
    endpoint so ASR finalizes immediately and emits asr_final without hitting
    the 45s per-turn timeout."""
    engine = ConversationEngine(
        backends={
            "asr": MockASR(transcript="关闭前说完的话", language="Chinese"),
            "tts": MockTTS(),
        },
        multi_utterance=True,
        timeouts={"asr_turn": 45.0},
    )
    transport = InProcessTransport()
    pcm = (np.ones(512, dtype=np.int16) * 4000).tobytes()
    await transport.feed_audio(pcm)
    # Close immediately while ASR is active (no asr_eos, no VAD speech_end)
    transport.end_input()

    await asyncio.wait_for(engine.run(transport), timeout=3.0)
    events = transport.drain_events_nowait()

    finals = [e for e in events if e.get("type") == "asr_final"]
    assert finals, f"expected asr_final on close, got {events}"
    assert any(e.get("text") == "关闭前说完的话" for e in finals), finals
    assert not any(e.get("type") == "error" for e in events), events


# ═══════════════════════════════════════════════════════════════════════
# 7. Final Codex review regression tests (3 Majors + 1 Minor)
# ═══════════════════════════════════════════════════════════════════════


@run_async
async def test_slow_llm_second_sentence_after_close_not_dropped_by_200ms_timeout():
    """Major 1: after end_input() marks asr_session_closed=True, a slow LLM
    that speaks sentence 1 (~80ms) and then pauses 350ms (>200ms queue timeout)
    before yielding sentence 2 + flush must NOT lose sentence 2."""
    from voxedge.backends.base import LLMBackend, LLMEvent
    import time

    class _SlowSecondSentenceTTS(_RecordingTTS):
        def generate_streaming(self, text, **kwargs):
            self.spoken.append(text)
            time.sleep(0.08)  # 80ms first-sentence synthesis
            yield b"\x01\x00" * 16

    class _SlowSecondSentenceLLM(LLMBackend):
        @property
        def name(self) -> str:
            return "slow-second-sentence-llm"

        async def stream(self, messages, **kw):  # pragma: no cover
            if False:
                yield ""

        async def stream_events(self, messages, **kw):
            yield LLMEvent(kind="text", text="第一句立刻播完。")
            await asyncio.sleep(0.35)  # > 200ms queue poll timeout!
            yield LLMEvent(kind="text", text="第二句延迟吐出。")
            yield LLMEvent(kind="finish", finish_reason="stop")

    tts = _SlowSecondSentenceTTS()
    engine = ConversationEngine(
        backends={
            "asr": MockASR(transcript="讲两句话"),
            "llm": _SlowSecondSentenceLLM(),
            "tts": tts,
        },
        multi_utterance=True,
        tts_language="zh",
    )
    transport = InProcessTransport()
    pcm = (np.ones(512, dtype=np.int16) * 4000).tobytes()
    await transport.feed_audio(pcm)
    # Close immediately so asr_session_closed=True while slow LLM runs.
    transport.end_input()

    await asyncio.wait_for(engine.run(transport), timeout=5.0)
    events = transport.drain_events_nowait()

    started = [e["sentence"] for e in events if e.get("type") == "tts_started"]
    assert started == ["第一句立刻播完。", "第二句延迟吐出。"], started
    assert tts.spoken == ["第一句立刻播完。", "第二句延迟吐出。"]
    dones = [e for e in events if e.get("type") == "tts_done"]
    assert any(e.get("session_complete") is False for e in dones), dones
    assert any(e.get("session_complete") is True for e in dones), dones


@run_async
async def test_tts_channel_run_propagates_parent_cancel_without_task_cancelling_py310():
    """Major 2: tts_sequencer must not depend on Python 3.11+ Task.cancelling();
    barge-in child cancel keeps consumer alive, while parent cancel propagates
    immediately without hanging."""
    import ast
    import inspect
    import voxedge.engine.tts_sequencer as seq_mod

    tree = ast.parse(inspect.getsource(seq_mod))
    uses_cancelling = any(
        (isinstance(node, ast.Attribute) and node.attr == "cancelling")
        or (isinstance(node, ast.Constant) and node.value == "cancelling")
        for node in ast.walk(tree)
    )
    assert not uses_cancelling, (
        "tts_sequencer.py must remain Python 3.10 compatible without Task.cancelling()"
    )

    # (a) Barge-in cancels child synth task -> consumer survives and speaks next turn
    tts = _RecordingTTS(block_on="被打断的旧句")
    engine = ConversationEngine(backends={"tts": tts}, multi_utterance=True)
    transport = InProcessTransport()
    session = Session(engine, transport)
    run_task = asyncio.create_task(session._tts.run())

    await session._tts.enqueue_text("被打断的旧句。")
    assert await asyncio.to_thread(tts.in_synth.wait, 2.0)
    session._tts.interrupt_synth()
    await asyncio.sleep(0.05)
    assert not run_task.done(), "barge-in child cancel must NOT kill consumer loop"

    await session._tts.enqueue_text("新回合句子。")
    session._tts.signal_close_flush()
    await asyncio.wait_for(run_task, timeout=3.0)
    assert "新回合句子。" in tts.spoken

    # (b) Parent cancel propagates immediately even if Task lacks .cancelling()
    tts2 = _RecordingTTS(block_on="卡住的句子")
    engine2 = ConversationEngine(backends={"tts": tts2}, multi_utterance=True)
    transport2 = InProcessTransport()
    session2 = Session(engine2, transport2)
    run_task2 = asyncio.create_task(session2._tts.run())

    await session2._tts.enqueue_text("卡住的句子。")
    assert await asyncio.to_thread(tts2.in_synth.wait, 2.0)
    run_task2.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(run_task2, timeout=2.0)


@run_async
async def test_manual_response_create_followed_by_immediate_abort_drops_stale_llm_turn():
    """Major 3: manual response.create snapshots turn_epoch synchronously before
    create_task(); an immediate abort bumping epoch to 2 prevents the scheduled
    response from adopting epoch 2 or enqueuing any text/flush."""
    from voxedge.backends.base import LLMBackend, LLMEvent

    llm_entered = 0

    class _CountingLLM(LLMBackend):
        @property
        def name(self) -> str:
            return "counting-llm"

        async def stream(self, messages, **kw):  # pragma: no cover
            if False:
                yield ""

        async def stream_events(self, messages, **kw):
            nonlocal llm_entered
            llm_entered += 1
            yield LLMEvent(kind="text", text="不应入队的旧回复。")
            yield LLMEvent(kind="finish", finish_reason="stop")

    tts = _RecordingTTS()
    engine = ConversationEngine(
        backends={"llm": _CountingLLM(), "tts": tts},
        multi_utterance=True,
        auto_create_response=False,
        tts_language="zh",
    )
    transport = InProcessTransport()
    session = Session(engine, transport)
    session._pending_response_text = "手动触发的旧问题"
    assert session.state.tts_epoch == 0

    # Schedule manual response at epoch 0, then IMMEDIATELY abort -> epoch 2
    await session._handle_response_create({})
    manual_task = session._manual_response_task
    assert manual_task is not None
    await session._bargein_tts()
    assert session.state.tts_epoch == 2

    await asyncio.wait_for(manual_task, timeout=2.0)

    assert llm_entered == 0, "aborted manual response must not start LLM under epoch 2"
    assert session._tts.q.empty(), "aborted manual response leaked text/flush into tts.q"
    assert tts.spoken == []


def test_low_latency_buffer_preserves_explicit_max_chars_and_rejects_contradictions():
    """Minor 1: explicit max_chars=5 converges omitted min/target down to 5
    without silently overwriting max_chars to 24; contradictions and mixed
    unknown keys always raise ValueError."""
    buf = LowLatencyTTSBuffer(language="zh", max_chars=5)
    assert (buf.min_chars, buf.target_chars, buf.max_chars) == (5, 5, 5)
    chunks = list(buf.add("一二三四五六七")) + list(buf.flush())
    assert chunks == ["一二三四五", "六七"]

    buf_first = LowLatencyTTSBuffer(language="zh", first_max_chars=5)
    assert (
        buf_first.first_min_chars,
        buf_first.first_target_chars,
        buf_first.first_max_chars,
    ) == (5, 5, 5)
    assert (buf_first.min_chars, buf_first.target_chars, buf_first.max_chars) == (15, 24, 40)

    # Explicit contradictions raise ValueError directly on LowLatencyTTSBuffer
    for kw in (
        {"min_chars": 10, "max_chars": 5},
        {"target_chars": 10, "max_chars": 5},
        {"min_chars": 10, "target_chars": 5},
        {"first_min_chars": 10, "first_max_chars": 5},
        {"first_target_chars": 10, "first_max_chars": 5},
        {"max_chars": 0},
        {"max_chars": -3},
        {"first_clause_enabled": "yes"},
    ):
        with pytest.raises(ValueError):
            LowLatencyTTSBuffer(language="zh", **kw)

    # Mixed valid + unknown keys in ConversationEngine raise ValueError (not TypeError)
    with pytest.raises(ValueError):
        ConversationEngine(
            backends={"tts": MockTTS()},
            low_latency_tts=True,
            tts_buffer_options={"min_chars": 8, "unknown_key": 1},
        )


# ═══════════════════════════════════════════════════════════════════════
# 8. Final Codex sign-off regressions (same-tick cancel, timeout-reap
#    parent cancel, explicit first_* validation when disabled)
# ═══════════════════════════════════════════════════════════════════════


@run_async
async def test_parent_cancel_on_same_tick_as_flush_emits_no_tts_done_and_raises():
    """Major 2a: cancelling _TTSChannel.run() on the exact same tick that
    _TTS_FLUSH resolves q.get() must NOT emit tts_done and must propagate
    CancelledError immediately (eliminating Python 3.10 wait_for bpo-42130)."""
    from voxedge.engine.tts_sequencer import _TTS_FLUSH

    engine = ConversationEngine(backends={"tts": MockTTS()}, multi_utterance=True)
    transport = InProcessTransport()
    session = Session(engine, transport)

    entered_get = asyncio.Event()
    dequeued: list = []
    orig_get = session._tts.q.get

    async def _instrumented_get():
        entered_get.set()
        item = await orig_get()
        dequeued.append(item)
        return item

    session._tts.q.get = _instrumented_get
    run_task = asyncio.create_task(session._tts.run())
    await asyncio.wait_for(entered_get.wait(), timeout=2.0)

    # Same-tick: resolve q.get() with _TTS_FLUSH AND cancel parent run_task!
    expected = (session.state.tts_epoch, _TTS_FLUSH)
    session._tts.q.put_nowait(expected)
    run_task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(run_task, timeout=2.0)

    assert dequeued == [expected], f"expected q.get() to dequeue flush on cancel tick, got {dequeued!r}"
    events = transport.drain_events_nowait()
    assert not any(e.get("type") == "tts_done" for e in events), events


@run_async
async def test_parent_cancel_during_sentence_timeout_subtask_reap_reaps_and_raises():
    """Major 2b: when a sentence hits its per-sentence deadline and _reap_subtask
    is waiting for the cancelled drain subtask to finish async cleanup,
    cancelling the parent _TTSChannel.run() task must reap the subtask completely
    and propagate CancelledError (never swallow it and continue waiting for EOF)."""
    import contextlib

    cleanup_entered = asyncio.Event()
    release_cleanup = asyncio.Event()
    cleanup_finished = asyncio.Event()

    tts = _RecordingTTS(block_on="超时慢句")
    engine = ConversationEngine(
        backends={"tts": tts},
        multi_utterance=True,
        timeouts={"tts_chunk": 5.0, "tts_sentence": 0.05},
    )
    transport = InProcessTransport()
    session = Session(engine, transport)

    @contextlib.asynccontextmanager
    async def _slow_cleanup_acquire(_slot: str):
        try:
            yield
        finally:
            cleanup_entered.set()
            await release_cleanup.wait()
            cleanup_finished.set()

    session._acquire = _slow_cleanup_acquire

    run_task = asyncio.create_task(session._tts.run())
    await session._tts.enqueue_text("超时慢句。")
    # Wait until sentence timeout fires -> task.cancel() -> drain enters __aexit__
    await asyncio.wait_for(cleanup_entered.wait(), timeout=2.0)

    # Cancel parent run_task while _reap_subtask is suspended waiting for cleanup
    run_task.cancel()
    await asyncio.sleep(0.02)
    release_cleanup.set()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(run_task, timeout=2.0)

    assert cleanup_finished.is_set(), "drain subtask must be cleanly reaped before raising"
    events = transport.drain_events_nowait()
    assert not any(e.get("type") == "error" for e in events), (
        f"parent cancel must not fall through to post-timeout send_error: {events}"
    )


def test_first_clause_disabled_still_validates_explicit_first_params():
    """Minor: even when first_clause_enabled=False, explicit first_* args must
    still be validated via _resolve_char_triple rather than silently ignored."""
    for kw in (
        {"first_min_chars": 10, "first_max_chars": 5},
        {"first_target_chars": 10, "first_max_chars": 5},
        {"first_min_chars": 10, "first_target_chars": 5},
        {"first_min_chars": -1},
        {"first_max_chars": 0},
        {"first_target_chars": True},
    ):
        with pytest.raises(ValueError):
            LowLatencyTTSBuffer(language="zh", first_clause_enabled=False, **kw)

    # Valid explicit first_* with first_clause_enabled=False passes validation
    # and resolves active first limits to steady-state defaults.
    buf = LowLatencyTTSBuffer(
        language="zh",
        first_clause_enabled=False,
        first_min_chars=8,
        first_max_chars=20,
    )
    assert (buf.first_min_chars, buf.first_target_chars, buf.first_max_chars) == (15, 24, 40)
