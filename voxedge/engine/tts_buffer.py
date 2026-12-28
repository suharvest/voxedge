"""Low-latency TTS chunk buffer — env-free port of server/core/v2v.py.

Faithful port of ``server/core/v2v.py`` ``LowLatencyTTSBuffer``, the
clause-level chunker the V2V handler selects for voice-agent TTFA (emits short
CJK clauses / bounded no-punctuation spans early instead of waiting for a full
sentence). The first emitted chunk of each turn uses tighter thresholds
(``first_min_chars`` / ``first_target_chars`` / ``first_max_chars``, default
CJK ``6 / 22 / 22``, Latin ``12 / 24 / 40``) so TTFA drops without mid-word
splits; subsequent chunks revert to steady-state (CJK ``15 / 24 / 40``, Latin
``24 / 48 / 80``). Calling :meth:`flush` or :meth:`reset` re-arms the first
clause for the next turn.

Spec §2 compliance: every chunk-sizing knob is CONSTRUCTOR-INJECTED rather than
read from environment variables.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, Optional

# Mirrors server/core/v2v.py — minimum chars before a hard break is honored.
DEFAULT_MIN_SENTENCE_CHARS = 2

# Per-language default chunk-sizing knobs (steady-state and first-clause).
_CJK_DEFAULTS = {"min_chars": 15, "target_chars": 24, "max_chars": 40}
_LATIN_DEFAULTS = {"min_chars": 24, "target_chars": 48, "max_chars": 80}
_CJK_FIRST_DEFAULTS = {
    "first_min_chars": 6,
    "first_target_chars": 22,
    "first_max_chars": 22,
}
_LATIN_FIRST_DEFAULTS = {
    "first_min_chars": 12,
    "first_target_chars": 24,
    "first_max_chars": 40,
}

_CJK_LANGS = ("zh", "chinese", "ja", "japanese", "ko", "korean")
_LEADING_STRIP_CHARS = " \t\r\n。！？!?；;，,、：:"


def _contains_cjk(text: str) -> bool:
    for ch in text:
        cp = ord(ch)
        if 0x4E00 <= cp <= 0x9FFF or 0x3040 <= cp <= 0x30FF or 0xAC00 <= cp <= 0xD7AF:
            return True
    return False


def _has_speakable_text(text: str) -> bool:
    """Return whether *text* contains something a TTS backend should voice."""
    return any(ch.isalnum() for ch in text)


@dataclass
class LowLatencyTTSBuffer:
    """Emit short TTS-ready chunks without waiting for full sentences.

    Intentionally separate from the conservative ``_SentenceBuffer``: this
    buffer optimizes voice-agent TTFA by emitting CJK clauses and bounded
    no-punctuation spans early.

    The first emitted chunk of each turn uses tighter thresholds
    (``first_min_chars`` / ``first_target_chars`` / ``first_max_chars``,
    default CJK ``6 / 22 / 22``, Latin ``12 / 24 / 40``); subsequent chunks
    revert to steady-state (CJK ``15 / 24 / 40``, Latin ``24 / 48 / 80``).
    Calling :meth:`flush` or :meth:`reset` starts a new turn.

    All chunk-sizing knobs are constructor-injected (spec §2: no env reads).
    """

    language: Optional[str] = None
    min_chars: Optional[int] = None
    target_chars: Optional[int] = None
    max_chars: Optional[int] = None
    first_min_chars: Optional[int] = None
    first_target_chars: Optional[int] = None
    first_max_chars: Optional[int] = None
    first_clause_enabled: Optional[bool] = None
    _buf: str = field(default="", init=False, repr=False)
    _emitted_chunks: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        lang = (self.language or "").strip().lower()
        cjk = lang in _CJK_LANGS
        defaults = _CJK_DEFAULTS if cjk else _LATIN_DEFAULTS
        first_defaults = _CJK_FIRST_DEFAULTS if cjk else _LATIN_FIRST_DEFAULTS

        explicit_steady = any(
            v is not None for v in (self.min_chars, self.target_chars, self.max_chars)
        )
        explicit_first = any(
            v is not None
            for v in (
                self.first_min_chars,
                self.first_target_chars,
                self.first_max_chars,
            )
        )

        if self.min_chars is None:
            self.min_chars = defaults["min_chars"]
        if self.target_chars is None:
            self.target_chars = defaults["target_chars"]
        if self.max_chars is None:
            self.max_chars = defaults["max_chars"]
        # Clamp ordering exactly as server/core/v2v.py.
        self.min_chars = max(2, int(self.min_chars))
        self.target_chars = max(self.min_chars, int(self.target_chars))
        self.max_chars = max(self.target_chars, int(self.max_chars))

        if self.first_clause_enabled is None:
            self.first_clause_enabled = not (explicit_steady and not explicit_first)

        if self.first_clause_enabled:
            if self.first_min_chars is None:
                self.first_min_chars = first_defaults["first_min_chars"]
            if self.first_target_chars is None:
                self.first_target_chars = first_defaults["first_target_chars"]
            if self.first_max_chars is None:
                self.first_max_chars = first_defaults["first_max_chars"]
            self.first_min_chars = max(2, int(self.first_min_chars))
            self.first_target_chars = max(
                self.first_min_chars, int(self.first_target_chars)
            )
            self.first_max_chars = max(
                self.first_target_chars, int(self.first_max_chars)
            )
        else:
            self.first_min_chars = self.min_chars
            self.first_target_chars = self.target_chars
            self.first_max_chars = self.max_chars

    def _active_limits(self) -> tuple[int, int, int]:
        if self._emitted_chunks == 0:
            return (
                int(self.first_min_chars),
                int(self.first_target_chars),
                int(self.first_max_chars),
            )
        return (int(self.min_chars), int(self.target_chars), int(self.max_chars))

    def add(self, chunk: str) -> Iterator[str]:
        if not chunk:
            return
        self._buf += chunk
        yield from self._emit_ready(final=False)

    def flush(self) -> Iterator[str]:
        try:
            yield from self._emit_ready(final=True)
        finally:
            self._emitted_chunks = 0

    def reset(self) -> None:
        """Discard buffered partial text and re-arm first-clause state."""
        self._buf = ""
        self._emitted_chunks = 0

    def is_empty(self) -> bool:
        return not self._buf.strip()

    def _emit_ready(self, *, final: bool) -> Iterator[str]:
        while True:
            part = self._next_chunk(final=final)
            if part is None:
                return
            if not part:
                continue
            self._emitted_chunks += 1
            yield part

    def _next_chunk(self, *, final: bool) -> Optional[str]:
        text = self._buf.lstrip(_LEADING_STRIP_CHARS)
        if text != self._buf:
            self._buf = text
        if not self._buf:
            return None

        if final:
            out = self._buf.strip()
            self._buf = ""
            return out if out and _has_speakable_text(out) else None

        min_chars, target_chars, max_chars = self._active_limits()
        is_cjk = _contains_cjk(self._buf) or (self.language or "").lower() in _CJK_LANGS
        hard_breaks = "。！？!?；;\n"
        soft_breaks = "，,、：:" if is_cjk else ",;:"
        bound = min(len(self._buf), max_chars)

        hard_idx = self._first_break_index(self._buf[:bound], hard_breaks)
        if hard_idx >= 0:
            end = hard_idx + 1
            if len(self._buf[:end].strip()) >= DEFAULT_MIN_SENTENCE_CHARS:
                return self._take(end)

        soft_idx = self._last_break_index(self._buf, soft_breaks, limit=bound)
        if soft_idx >= 0 and len(self._buf[: soft_idx + 1].strip()) >= min_chars:
            return self._take(soft_idx + 1)
        if soft_idx >= 0 and len(self._buf.strip()) >= target_chars:
            return self._take(bound)

        length_cut_threshold = max_chars if is_cjk else target_chars
        if len(self._buf.strip()) < length_cut_threshold:
            return None

        end = self._choose_length_cut(
            is_cjk=is_cjk,
            min_chars=min_chars,
            target_chars=target_chars,
            max_chars=max_chars,
        )
        if end <= 0:
            return None
        return self._take(end)

    def _take(self, end: int) -> str:
        out = self._buf[:end].strip()
        self._buf = self._buf[end:].lstrip()
        return out if out and _has_speakable_text(out) else ""

    @staticmethod
    def _first_break_index(text: str, chars: str) -> int:
        found = [text.find(ch) for ch in chars if text.find(ch) >= 0]
        return min(found) if found else -1

    @staticmethod
    def _last_break_index(text: str, chars: str, *, limit: int) -> int:
        window = text[:limit]
        found = [window.rfind(ch) for ch in chars if window.rfind(ch) >= 0]
        return max(found) if found else -1

    def _choose_length_cut(
        self,
        *,
        is_cjk: bool,
        min_chars: int,
        target_chars: int,
        max_chars: int,
    ) -> int:
        limit = min(len(self._buf), max_chars)
        if is_cjk:
            soft_idx = self._last_break_index(self._buf, "，,、：:", limit=limit)
            if soft_idx >= min_chars - 1:
                return soft_idx + 1
            return limit

        window = self._buf[:limit]
        for idx in range(len(window) - 1, min_chars - 2, -1):
            if window[idx].isspace():
                return idx + 1
        return min(len(self._buf), target_chars)


__all__ = ["LowLatencyTTSBuffer"]
