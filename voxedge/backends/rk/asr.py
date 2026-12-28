"""RK ASR adapter — voxedge adapter.

adapted from app/backends/rk/asr.py + app/core/rk_*.py (2026-05-30), dedup
after registry switch.

Wraps ``rkvoice_stream.create_asr()`` output to fit the voxedge ASRBackend
interface. The two ABCs (voxedge's in ``voxedge.backends.base`` and
rkvoice-stream's in ``rkvoice_stream.engine.asr``) are intentionally
near-identical; this module bridges the capability enum and forwards methods.

Differences from the production copy (decoupling per spec §3.1 / §10):
  * ABCs imported from ``voxedge.backends.base`` (not ``app.core.*``);
    ``ConcurrencyCapability`` from ``voxedge.engine.concurrency_capability``.
  * ALL ``os.environ.get(...)`` reads (``RK_PLATFORM``,
    ``ASR_ENERGY_SPLIT_RMS``, ``ASR_ENERGY_MIN_SILENCE_MS``, long-audio
    threshold) replaced by an explicit ``RKASRConfig`` dataclass injected at
    construction time. voxedge has no module-scope or hardcoded env reads.
  * ``import rkvoice_stream`` stays inside ``__init__`` (lazy) so this module
    imports cleanly on a machine without the optional ``voxedge[rk]`` extra /
    rknn runtime (e.g. a Mac dev box).

Long-audio guard (from the production copy): the Qwen3-on-RKLLM pipeline has a
512-token decoder context cap and a sliding-window decoder that snowballs
garbage from one chunk into the next. On audio >~10s the model often bails to
its own instruction suffix ("转录") or hallucinates only the last segment. We
fix this in the adapter layer (no submodule changes) by:
  (a) energy-RMS splitting long audio into <=4.5s segments at silence
  (b) running each segment as an INDEPENDENT inner.transcribe() (fresh
      StreamSession internally → no cross-segment prefix poisoning)
  (c) discarding placeholder echoes (e.g. just "转录" or "转录：")
  (d) joining with a language-aware separator
"""
from __future__ import annotations

import io
import logging
import os
import wave
from dataclasses import dataclass
from typing import Optional

import numpy as np

from voxedge.audio.segment import split_at_silence_energy
from voxedge.backends.base import (
    ASRBackend,
    ASRCapability,
    ASRStream,
    TranscriptionResult,
)
from voxedge.engine.concurrency_capability import ConcurrencyCapability

logger = logging.getLogger(__name__)


# ── env → config mapping (defaults byte-equal to production env defaults) ────
# Original env var                  → RKASRConfig field
#   RK_PLATFORM                     → platform                 (default "rk3576")
#     accepted: "rk3576" | "rk3588" | "rv1126b"
#   ASR_ENERGY_SPLIT_RMS            → energy_split_rms         (default 0.003)
#   ASR_ENERGY_MIN_SILENCE_MS       → energy_min_silence_ms    (default 120)
#   (literal _LONG_AUDIO_THRESHOLD_S) → long_audio_threshold_s (default 15.0)

# Segmentation constants (unchanged from production; not env-derived).
_VAD_MAX_SEG_SEC = 4.5
_VAD_MIN_SEG_SEC = 0.5
_VAD_FRAME_MS = 20

# Outputs that mean "model gave up and echoed its own instruction suffix" —
# drop these from the joined transcript.
_PLACEHOLDER_OUTPUTS = {
    "", "转录", "转录。", "转录：", "转录:",
    "transcription", "transcription.", "transcription:",
}


@dataclass
class RKASRConfig:
    """Explicit construction-time config for :class:`RKASRBackend`.

    Every field default is identical to the production env default; nothing
    here reads ``os.environ``.

    ``platform`` mirrors the old ``RK_PLATFORM`` env (default ``"rk3576"``).
    Accepted values: ``"rk3576"``, ``"rk3588"``, ``"rv1126b"``.

    NOTE — this field is descriptive, not the actual driver. The underlying
    ``rkvoice_stream`` engine reads ``RK_PLATFORM`` from the **process
    environment** at ``create_asr()`` time (it is not injected from this
    dataclass), and uses it both to select the per-SoC ``.rknn`` and to pick
    the ``init_runtime()`` convention (multi-core rk3576/rk3588 take an NPU
    core mask; single-core rv1126b must init without one). So set the
    ``RK_PLATFORM`` env and this field to the **same** value. For SenseVoice,
    rv1126b and rk3576 use **w4a16** encoders and rk3588 uses **scaling-fp16**.
    The energy-split / long-audio-threshold fields were previously read from
    env *inside* the splitter on every call; they are now injected once.

    **Encoder file requirement (streaming partials)**
    chunk_confirm streaming mode requires at least one ≤4 s encoder model to
    deliver partial transcriptions during the audio window.  The underlying
    ``rkvoice_stream`` engine reads ``ASR_ENCODER_SIZES`` from the process
    environment; when unset it loads every ``*.rknn`` file found under
    ``<ASR_MODEL_DIR>/encoder/<platform>/``.

    HF artifact sets (``harvestsu/seeed-local-voice-rk-artifacts``) ship all
    three sizes (2 s / 4 s / 15 s).  If you mount a custom model directory,
    ensure it contains the 2 s and 4 s encoder files **or** set
    ``ASR_ENCODER_SIZES=2,4,15`` explicitly.  Deploying only the 15 s model
    silently disables streaming partials (each hop takes ~6 s, longer than
    real-time audio push); rkvoice_stream ≥2026-06-23 emits a WARNING on
    startup when this condition is detected.
    """

    platform: str = "rk3576"  # "rk3576" | "rk3588" | "rv1126b"
    energy_split_rms: float = 0.003
    energy_min_silence_ms: int = 120
    long_audio_threshold_s: float = 15.0
    # Optional stable artifact name for the runtime-artifact manifest
    # (voxedge.artifacts). None preserves the existing host-mounted behaviour.
    artifact_ref: Optional[str] = None
    # How many concurrent *sessions* (WebSocket connections) the host may
    # admit. Only raised for inner backends whose inference is confined to
    # finalize(); see ``_SESSION_SAFE_INNER_BACKENDS``.
    max_sessions: int = 4


def _split_at_silence_energy(
    audio: np.ndarray,
    sr: int = 16000,
    *,
    energy_split_rms: float = 0.003,
    energy_min_silence_ms: int = 120,
) -> list[np.ndarray]:
    """RK's tuning of the shared silence splitter.

    RK cuts more eagerly than the TRT-Edge-LLM caller (120 ms of silence rather
    than 80 to accept a cut, 1.5 s rather than 2.0 before a tail is folded back
    into its neighbour), which is why these are passed explicitly instead of
    taking the shared defaults.
    """
    return split_at_silence_energy(
        audio,
        sr,
        split_rms=energy_split_rms,
        min_silence_ms=energy_min_silence_ms,
        max_seg_s=_VAD_MAX_SEG_SEC,
        min_seg_s=_VAD_MIN_SEG_SEC,
        frame_ms=_VAD_FRAME_MS,
        min_tail_s=1.5,
    )


def _float_to_wav_bytes(samples: np.ndarray, sr: int = 16000) -> bytes:
    pcm = np.clip(samples, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _wav_to_float(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(wav_bytes)) as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return pcm, sr


def _resample_to_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    if sr == 16000:
        return audio
    ratio = 16000 / sr
    new_len = int(len(audio) * ratio)
    idx = np.linspace(0, len(audio) - 1, new_len)
    return np.interp(idx, np.arange(len(audio)), audio).astype(np.float32)


def _to_str(value) -> str:
    """rkvoice-stream's inner.finalize() returns a structured dict, not a
    plain string. Unwrap the canonical 'text' field recursively (and tolerate
    plain str / None inputs)."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return _to_str(value.get("text", ""))
    if value is None:
        return ""
    return str(value)


def _unpack_inner_final(raw) -> tuple[str, Optional[str]]:
    """Normalise an inner backend's ``finalize()`` return.

    qwen3_rk returns ``(text, language)`` per the newer ASRStream contract;
    every other rkvoice backend returns a plain string. Without this, the
    tuple reaches ``_clean_segment_text``/``str()`` and captions render as
    ``"('今天天气怎么样？', '')"``.
    """
    if isinstance(raw, tuple):
        text = raw[0] if raw else ""
        lang = raw[1] if len(raw) > 1 else None
        return (text or ""), (lang or None)
    return (raw or ""), None


def _clean_segment_text(text) -> str:
    """Drop model-bailout placeholders. Tolerates dict/str/None inputs."""
    s = _to_str(text)
    if not s:
        return ""
    stripped = s.strip()
    if stripped in _PLACEHOLDER_OUTPUTS:
        return ""
    # Some bailouts pad with whitespace/newlines around the placeholder
    if stripped.rstrip("。：:.\n ") in _PLACEHOLDER_OUTPUTS:
        return ""
    return stripped


from voxedge.text.join import join_segments as _join_segments  # noqa: E402


# ---------------------------------------------------------------------------
# Stream adapter
# ---------------------------------------------------------------------------


class _UnloadRaceError(RuntimeError):
    """Raised by the stream adapter when its backing inner has been unloaded
    mid-stream. Distinguishes "known unload race" from native RuntimeError
    surfaced by rkvoice_stream itself."""


class _RKASRStreamAdapter(ASRStream):
    """Forwards accept_waveform to the inner stream for partial emission, but
    intercepts finalize: if the accumulated audio is longer than the long-audio
    threshold, segment + per-segment transcribe instead of trusting the inner's
    sliding-window decoder (which snowballs garbage past ~10s)."""

    #: 内层 ParaformerRKNNStream 没有任何释放接口；NPU 运行时是
    #: _RknnRuntime.release()，归 backend 所有且跨流共享，不由单个流释放。
    OWNS_RESOURCES = False

    def __init__(self, inner, backend: "RKASRBackend", language: str = "auto"):
        self._inner = inner
        self._backend = backend
        self._language = language
        self._chunks: list[np.ndarray] = []
        self._sample_rate = 16000

    # Every inner/backend._inner deref guards against the unload race window —
    # manager hard-closes the WS on profile swap, but a stream task in flight
    # may still touch the adapter one more time. Raise a dedicated
    # _UnloadRaceError (subclass of RuntimeError) so callers can distinguish
    # "known unload race" from a native RuntimeError surfaced by the
    # rkvoice_stream inner.
    def _live_inner(self):
        inner = self._inner
        if inner is None:
            raise _UnloadRaceError(
                "RK ASR stream adapter inner was unloaded; stream is dead"
            )
        return inner

    def _live_backend_inner(self):
        backend = self._backend
        inner = getattr(backend, "_inner", None) if backend is not None else None
        if inner is None:
            raise _UnloadRaceError(
                "RK ASR backend was unloaded; stream is dead"
            )
        return inner

    @property
    def immediate_client_eos_cancel_safe(self) -> bool:
        return bool(
            getattr(self._inner, "immediate_client_eos_cancel_safe", False)
        )

    @property
    def prefer_backend_endpoint_vad(self) -> bool:
        return bool(
            getattr(self._inner, "prefer_backend_endpoint_vad", False)
        )

    @property
    def allow_frontend_eou_finalize(self) -> bool:
        return bool(
            getattr(self._inner, "allow_frontend_eou_finalize", False)
        )

    @property
    def frontend_eou_min_audio_s(self) -> float:
        return max(
            0.0,
            float(getattr(self._inner, "frontend_eou_min_audio_s", 0.0) or 0.0),
        )

    @property
    def _long_audio_threshold_s(self) -> float:
        backend = self._backend
        if backend is not None:
            return backend._config.long_audio_threshold_s
        return 15.0

    def accept_waveform(self, sample_rate: int, samples: np.ndarray) -> None:
        inner = self._live_inner()
        self._sample_rate = sample_rate
        # Buffer for our own finalize path. Cheap copy; the underlying memory
        # is already a numpy array.
        if samples.dtype != np.float32:
            samples = samples.astype(np.float32)
        self._chunks.append(samples)
        inner.accept_waveform(sample_rate, samples)

    def finalize(self):
        inner = self._live_inner()
        if not self._chunks:
            text, lang = _unpack_inner_final(inner.finalize())
            return text, lang
        audio = np.concatenate(self._chunks)
        dur_s = len(audio) / max(self._sample_rate, 1)
        if dur_s <= self._long_audio_threshold_s:
            text, lang = _unpack_inner_final(inner.finalize())
            return _clean_segment_text(text), lang

        # Long path: segment + per-segment offline transcribe via inner.
        audio = _resample_to_16k(audio, self._sample_rate)
        backend = self._backend
        cfg = backend._config if backend is not None else RKASRConfig()
        try:
            segments = _split_at_silence_energy(
                audio,
                16000,
                energy_split_rms=cfg.energy_split_rms,
                energy_min_silence_ms=cfg.energy_min_silence_ms,
            )
        except Exception as e:
            logger.warning("RK ASR splitter failed (%.1fs audio): %s", dur_s, e)
            segments = [audio]

        texts: list[str] = []
        for seg in segments:
            if len(seg) / 16000 < 0.4:
                continue
            wav_bytes = _float_to_wav_bytes(seg, 16000)
            try:
                backend_inner = self._live_backend_inner()
                result = backend_inner.transcribe(
                    wav_bytes, language=self._language
                )
            except _UnloadRaceError:
                # Backend was unloaded mid-finalize — propagate so the
                # caller distinguishes this from a true transcribe error.
                # Native RuntimeError from transcribe() still falls through
                # to the broad except below and is logged-and-skipped.
                raise
            except Exception as e:
                logger.warning(
                    "RK ASR segment failed (%.1fs): %s", len(seg) / 16000, e
                )
                continue
            seg_text = _clean_segment_text(getattr(result, "text", "") or "")
            if seg_text:
                texts.append(seg_text)

        # Discard the inner's sliding-window result entirely — it's the
        # poisoned snowball. Some inners need their state torn down; trust
        # the GC and a fresh stream next call.
        return _join_segments(texts, self._language), None

    def prepare_finalize(self) -> None:
        self._live_inner().prepare_finalize()

    def cancel_and_finalize(self) -> None:
        self._live_inner().cancel_and_finalize()

    def abort_partial_decode(self) -> None:
        """Forward partial-decode abort when supported; safe no-op otherwise."""
        inner = self._live_inner()
        abort = getattr(inner, "abort_partial_decode", None)
        if callable(abort):
            abort()

    def get_partial(self) -> tuple[str, bool]:
        return self._live_inner().get_partial()


# ---------------------------------------------------------------------------
# Capability map + backend
# ---------------------------------------------------------------------------

_CAP_MAP = {
    "offline": ASRCapability.OFFLINE,
    "streaming": ASRCapability.STREAMING,
    "multi_language": ASRCapability.MULTI_LANGUAGE,
}


# Inner rkvoice-stream backends whose inference happens ONLY inside
# ``finalize()`` — they use the generic ``OfflineAccumulateStream`` adapter,
# whose ``accept_waveform`` only appends to a buffer and whose ``get_partial``
# returns ("", False) without touching the NPU. Those are the only ones where
# the host may hold more sessions than in-flight inferences: everything that
# reaches the shared RKNN context passes through the host's per-utterance slot.
#
# Deliberately an allow-list, not a deny-list. A new inner backend defaults to
# the conservative 1:1 until someone checks where its inference actually runs.
_SESSION_SAFE_INNER_BACKENDS = frozenset({"sensevoice_rknn"})

# Inner backends that build one NPU context per core and dispatch inference
# from a pool, so two calls may be in flight at once. Kept separate from
# ``_SESSION_SAFE_INNER_BACKENDS``: session safety is about *where* a backend
# infers (finalize only), parallelism is about *how many* contexts it holds.
_PARALLEL_INNER_BACKENDS = frozenset({"sensevoice_rknn"})

# Physical NPU cores per SoC, mirroring rkvoice-stream's
# ``sensevoice_rknn._PLATFORM_WORKERS``. Used only to answer "is more than one
# context expected here"; the backend itself decides how many it actually
# builds and degrades on its own if a core refuses.
_PLATFORM_NPU_CORES = {"rk3588": 3, "rk3576": 2}


def _resolve_max_sessions(profile=None) -> int:
    """Session capacity to declare, from profile → process env → default.

    ``concurrency_capability`` is a classmethod, and the host's capability
    probe calls it without a profile (it builds a config-bearing stub and
    invokes the bound classmethod). The process env is the reliable layer in
    that case: the host exports a profile's ``env`` block into ``os.environ``
    before backends are imported, so ``ASR_BACKEND`` is readable either way.
    This is the only place in this module that reads the environment;
    ``RKASRConfig`` itself stays env-free.
    """
    env: dict = {}
    if isinstance(profile, dict):
        block = profile.get("env")
        if isinstance(block, dict):
            env = block

    def _get(name: str) -> str:
        value = env.get(name)
        if value is None:
            value = os.environ.get(name)
        return str(value or "").strip()

    inner = _get("ASR_BACKEND").lower()
    if inner not in _SESSION_SAFE_INNER_BACKENDS:
        return 1

    raw = _get("ASR_MAX_SESSIONS")
    if raw:
        try:
            n = int(raw)
        except ValueError:
            logger.warning(
                "ASR_MAX_SESSIONS=%r is not an integer; using default %d",
                raw, RKASRConfig.max_sessions,
            )
            return RKASRConfig.max_sessions
        if n < 1:
            logger.warning("ASR_MAX_SESSIONS=%d must be >= 1; using 1", n)
            return 1
        return n
    return RKASRConfig.max_sessions


def _resolve_parallel_inference(profile=None) -> bool:
    """Whether the inner backend can hold more than one inference at a time.

    True only when the inner backend builds a per-core NPU worker pool *and*
    the SoC (or ``SENSEVOICE_RKNN_WORKERS``) leaves it more than one core to
    bind. The same two inputs rkvoice-stream reads, read the same way, so the
    two never disagree about whether the pool is wide.
    """
    env: dict = {}
    if isinstance(profile, dict):
        block = profile.get("env")
        if isinstance(block, dict):
            env = block

    def _get(name: str) -> str:
        value = env.get(name)
        if value is None:
            value = os.environ.get(name)
        return str(value or "").strip()

    if _get("ASR_BACKEND").lower() not in _PARALLEL_INNER_BACKENDS:
        return False

    raw = _get("SENSEVOICE_RKNN_WORKERS")
    if raw:
        try:
            return int(raw) > 1
        except ValueError:
            logger.warning(
                "SENSEVOICE_RKNN_WORKERS=%r is not an integer; "
                "falling back to the SoC core count", raw,
            )
    return _PLATFORM_NPU_CORES.get(_get("RK_PLATFORM").lower(), 1) > 1


class RKASRBackend(ASRBackend):
    """Adapter around rkvoice_stream.create_asr().

    Backend selection is delegated to rkvoice-stream itself via the
    ``ASR_BACKEND`` env var (set in the rk3576/rk3588 profile / process env);
    that env is read by rkvoice-stream, not by this adapter.
    """

    @classmethod
    def concurrency_capability(cls, profile=None):
        """Declare concurrency for RK NPU ASR.

        Two different numbers:

        ``max_concurrent`` — connections the host may admit. Audio arrival is
        bursty and mostly silence: at RTF ~0.135 the NPU is idle most of the
        wall clock even with one talker, so tying the connection count to the
        inference count refused clients against an idle device.

        Only raised for inner backends that do all their inference inside
        ``finalize()``, which is the only call the host takes its
        per-utterance slot around. A streaming inner backend (paraformer_rknn,
        qwen3_rk) also infers inside ``get_partial()``, which the host calls on
        the event-loop thread outside that slot — interleaving sessions there
        would put two inferences on the shared context at once. Those keep the
        conservative 1.

        ``supports_parallel`` — whether those admitted sessions may be inside
        the runtime simultaneously. True once the inner backend builds one
        ``RKNNLite`` context per NPU core and dispatches inference from a pool
        (rkvoice-stream's ``sensevoice_rknn``, on a multi-core SoC); the pool
        never hands one context to two callers, so overlapping calls are safe.
        False for a single shared context and for every SoC with one core.

        The host reads the pair as "admit ``max_concurrent`` sessions, run
        ``max_concurrent`` inferences", which oversubscribes a pool of W < N
        contexts — harmless (the extra callers block on the pool) but it moves
        the backlog out of the host's bounded FIFO queue, where it is visible
        and rejectable, into an invisible wait inside the backend. Deployments
        set ``OVS_ASR_INFER_CONCURRENCY`` to the pool width so the queue stays
        where it can be observed.
        """
        return ConcurrencyCapability(
            supports_parallel=_resolve_parallel_inference(profile),
            max_concurrent=_resolve_max_sessions(profile),
            is_stateful=True,
            requires_exclusive_device=True,
            scaling_mode="external_managed",
        )

    def __init__(self, config: Optional[RKASRConfig] = None):
        # Lazy init (matches the Jetson backends' lifecycle): __init__ only
        # stores config — the heavy ``rkvoice_stream.create_asr()`` NPU init is
        # deferred to ``preload()``. Keeps construction cheap so the capability
        # resolver / health wiring can build the object without triggering NPU
        # init or requiring the aarch64-only ``voxedge[rk]`` extra. The
        # BackendManager always calls ``preload()`` after the factory, so the
        # runtime methods below still see a live ``_inner``.
        self._config = config or RKASRConfig()
        self._inner = None
        self._platform = self._config.platform
        # Sensible cached defaults until ``preload()`` populates the real
        # values (also the post-unload fallback so status queries don't crash
        # on ``self._inner is None``).
        self._cached_name = "rk:unknown"
        self._cached_sample_rate = 0
        self._cached_capabilities: set[ASRCapability] = set()

    def _ensure_inner(self) -> None:
        """Create the rkvoice-stream inner backend (NPU init) on first use.

        Deferred out of ``__init__`` so construction stays cheap. Idempotent.
        The friendly dependency check (naming the ``rk`` extra) runs here — the
        aarch64-only wheel is never present on a Mac / x86_64 dev box, so we
        only require it at the moment NPU init is actually needed.
        """
        if self._inner is not None:
            return
        from voxedge.backends._deps import check_rk_deps

        check_rk_deps()
        from rkvoice_stream import create_asr

        self._inner = create_asr()
        try:
            self._cached_name = f"rk:{self._inner.name}"
        except Exception:
            self._cached_name = "rk:unknown"
        try:
            self._cached_sample_rate = int(self._inner.sample_rate)
        except Exception:
            self._cached_sample_rate = 0
        try:
            cached_caps: set[ASRCapability] = set()
            for cap in self._inner.capabilities:
                value = cap.value if hasattr(cap, "value") else str(cap)
                mapped = _CAP_MAP.get(value)
                if mapped is not None:
                    cached_caps.add(mapped)
            # Offline backends opting into pseudo-streaming expose STREAMING via
            # the supports_offline_streaming flag, not the capabilities set —
            # forward it so OVS sees the adapter as streaming-capable.
            if getattr(self._inner, "supports_offline_streaming", False):
                cached_caps.add(ASRCapability.STREAMING)
            self._cached_capabilities = cached_caps
        except Exception:
            self._cached_capabilities = set()

        # The capability we published at startup was derived from config, not
        # from the object that actually loaded. If an older rkvoice-stream
        # (one shared RKNNLite context) ends up behind a profile that declares
        # parallel inference, the host will send two calls into a runtime that
        # cannot take them. Nothing can be renegotiated this late — the gate is
        # already sized — so say so loudly rather than corrupt inference.
        if _resolve_parallel_inference() and not getattr(
            self._inner, "supports_parallel", False
        ):
            logger.error(
                "RK ASR: profile declares parallel inference but inner backend "
                "%r reports supports_parallel=False (max_concurrent=%s). "
                "Pin rkvoice-stream >= the per-core worker pool, or set "
                "OVS_ASR_INFER_CONCURRENCY=1.",
                getattr(self._inner, "name", "?"),
                getattr(self._inner, "max_concurrent", "?"),
            )

    @property
    def name(self) -> str:
        if self._inner is None:
            return self._cached_name
        return f"rk:{self._inner.name}"

    @property
    def capabilities(self) -> set[ASRCapability]:
        if self._inner is None:
            return set(self._cached_capabilities)
        out: set[ASRCapability] = set()
        for cap in self._inner.capabilities:
            value = cap.value if hasattr(cap, "value") else str(cap)
            mapped = _CAP_MAP.get(value)
            if mapped is not None:
                out.add(mapped)
        if getattr(self._inner, "supports_offline_streaming", False):
            out.add(ASRCapability.STREAMING)
        return out

    @property
    def sample_rate(self) -> int:
        if self._inner is None:
            return self._cached_sample_rate
        return self._inner.sample_rate

    def is_ready(self) -> bool:
        if self._inner is None:
            return False
        return self._inner.is_ready()

    @property
    def prefer_backend_endpoint_vad(self) -> bool:
        inner = self._inner
        return bool(getattr(inner, "prefer_backend_endpoint_vad", False))

    @property
    def allow_frontend_eou_finalize(self) -> bool:
        inner = self._inner
        return bool(getattr(inner, "allow_frontend_eou_finalize", False))

    @property
    def frontend_eou_min_audio_s(self) -> float:
        inner = self._inner
        return max(
            0.0,
            float(getattr(inner, "frontend_eou_min_audio_s", 0.0) or 0.0),
        )

    def preload(self) -> None:
        # Lazy first-load: build the inner backend (NPU init) here rather than
        # in __init__. After ``unload()`` this re-creates it, matching the
        # BackendManager reload contract (factory → preloader).
        self._ensure_inner()
        self._inner.preload()

    def unload(self) -> None:
        """Drop the rkvoice-stream inner backend handle. Idempotent.

        ``supports_hot_reload`` stays False — see RKTTSBackend.unload().
        """
        if self._inner is None:
            return
        try:
            self._inner = None
            import gc
            gc.collect()
        except Exception:
            logger.exception("RKASRBackend.unload failed; continuing")

    def transcribe(self, audio_bytes: bytes, language: str = "auto") -> TranscriptionResult:
        if self._inner is None:
            raise RuntimeError("RKASRBackend not loaded (was unloaded)")
        cfg = self._config
        # Long-audio guard: if WAV is longer than the threshold, split at
        # silence and run each segment through inner.transcribe() independently
        # (fresh session internally), then concatenate. Mirrors the streaming
        # finalize path.
        try:
            audio, sr = _wav_to_float(audio_bytes)
        except Exception:
            audio, sr = np.empty(0, dtype=np.float32), 16000
        dur_s = len(audio) / max(sr, 1)

        if dur_s <= cfg.long_audio_threshold_s:
            result = self._inner.transcribe(audio_bytes, language=language)
            text = _clean_segment_text(getattr(result, "text", "") or "")
            meta = getattr(result, "meta", {}) or {}
            return TranscriptionResult(text=text, language=result.language, meta=meta)

        audio = _resample_to_16k(audio, sr)
        try:
            segments = _split_at_silence_energy(
                audio,
                16000,
                energy_split_rms=cfg.energy_split_rms,
                energy_min_silence_ms=cfg.energy_min_silence_ms,
            )
        except Exception as e:
            logger.warning("RK ASR splitter failed offline (%.1fs): %s", dur_s, e)
            segments = [audio]

        texts: list[str] = []
        last_lang = language
        for seg in segments:
            if len(seg) / 16000 < 0.4:
                continue
            wav_seg = _float_to_wav_bytes(seg, 16000)
            try:
                result = self._inner.transcribe(wav_seg, language=language)
            except Exception as e:
                logger.warning(
                    "RK ASR offline segment failed (%.1fs): %s", len(seg) / 16000, e
                )
                continue
            seg_text = _clean_segment_text(getattr(result, "text", "") or "")
            if seg_text:
                texts.append(seg_text)
            last_lang = getattr(result, "language", last_lang) or last_lang

        return TranscriptionResult(
            text=_join_segments(texts, language),
            language=last_lang,
        )

    def create_stream(
        self,
        language: str = "auto",
        stream_options: dict | None = None,
    ) -> ASRStream:
        if self._inner is None:
            raise RuntimeError("RKASRBackend not loaded (was unloaded)")
        return _RKASRStreamAdapter(
            self._inner.create_stream(
                language=language,
                stream_options=stream_options,
            ),
            self,
            language=language,
        )
