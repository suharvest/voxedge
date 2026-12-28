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


def _resolve_char_triple(
    min_v: Optional[int],
    target_v: Optional[int],
    max_v: Optional[int],
    *,
    default_min: int,
    default_target: int,
    default_max: int,
    prefix: str = "",
) -> tuple[int, int, int]:
    """Resolve and validate a ``(min, target, max)`` char-limit triple.

    Explicitly provided values are NEVER silently overwritten:
    - Non-positive / non-int / bool explicit values raise ``ValueError``.
    - Contradictory explicit pairs (``min > target``, ``target > max``,
      ``min > max``) raise ``ValueError``.
    - Omitted ``target`` / ``min`` converge down to ``min(default, max)`` when
      an explicit ``max`` is tighter than the default (e.g. ``max_chars=5``
      yields ``(5, 5, 5)`` rather than silently raising ``max_chars`` to 24).
    """
    names = (f"{prefix}min_chars", f"{prefix}target_chars", f"{prefix}max_chars")
    vals = (min_v, target_v, max_v)
    for name, val in zip(names, vals):
        if val is None:
            continue
        if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
            raise ValueError(f"{name} must be a positive int, got {val!r}")

    if min_v is not None and target_v is not None and min_v > target_v:
        raise ValueError(f"Invalid {names[0]}={min_v} > {names[1]}={target_v}")
    if target_v is not None and max_v is not None and target_v > max_v:
        raise ValueError(f"Invalid {names[1]}={target_v} > {names[2]}={max_v}")
    if min_v is not None and max_v is not None and min_v > max_v:
        raise ValueError(f"Invalid {names[0]}={min_v} > {names[2]}={max_v}")

    if max_v is not None:
        r_max = max_v
    else:
        r_max = max(default_max, target_v or 0, min_v or 0)

    if target_v is not None:
        r_target = target_v
    else:
        r_target = min(max(default_target, min_v or 0), r_max)

    if min_v is not None:
        r_min = min_v
    else:
        r_min = min(default_min, r_target, r_max)
        r_min = max(min(2, r_target), r_min)

    return r_min, r_target, r_max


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

        self.min_chars, self.target_chars, self.max_chars = _resolve_char_triple(
            self.min_chars,
            self.target_chars,
            self.max_chars,
            default_min=defaults["min_chars"],
            default_target=defaults["target_chars"],
            default_max=defaults["max_chars"],
        )

        if self.first_clause_enabled is None:
            self.first_clause_enabled = not (explicit_steady and not explicit_first)
        elif not isinstance(self.first_clause_enabled, bool):
            raise ValueError(
                f"first_clause_enabled must be bool, got {type(self.first_clause_enabled).__name__}"
            )

        if self.first_clause_enabled or explicit_first:
            resolved_first = _resolve_char_triple(
                self.first_min_chars,
                self.first_target_chars,
                self.first_max_chars,
                default_min=first_defaults["first_min_chars"],
                default_target=first_defaults["first_target_chars"],
                default_max=first_defaults["first_max_chars"],
                prefix="first_",
            )

        if self.first_clause_enabled:
            (
                self.first_min_chars,
                self.first_target_chars,
                self.first_max_chars,
            ) = resolved_first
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
