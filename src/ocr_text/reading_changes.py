"""Read-only comparison of the selected image readings. Never rewrite OCR text."""
from difflib import SequenceMatcher
import re
import unicodedata

from ocr_text.numeric_guard import preserves_numeric_evidence

_STAGES = ("context_retry", "numeric_context_retry", "long_line_retry")
_TONES = frozenset("\u0300\u0301\u0303\u0309\u0323")
_WORD = re.compile(r"\w+")


def _tone_only(a, b):
    def strip_tones(word):
        return "".join(c for c in unicodedata.normalize("NFD", word.casefold()) if c not in _TONES)
    return a.casefold() != b.casefold() and strip_tones(a) == strip_tones(b)


def word_changes(before, after):
    """One-based NFC word positions, preserving order and repeated words."""
    left, right = (_WORD.findall(unicodedata.normalize("NFC", value)) for value in (before, after))
    if len(left) * len(right) > 250_000:
        return None
    edits = []
    for op, i, j, a, b in SequenceMatcher(None, left, right, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        old, new = left[i:j], right[a:b]
        if op == "replace" and len(old) == len(new):
            for offset, (x, y) in enumerate(zip(old, new, strict=True)):
                if x == y:
                    continue
                kind = "case" if x.casefold() == y.casefold() else "tone" if _tone_only(x, y) else "replace"
                edits.append(dict(kind=kind, before=[x], after=[y], before_pos=i+offset+1, after_pos=a+offset+1))
        else:
            edits.append(dict(kind=op, before=old, after=new, before_pos=i+1 if old else None, after_pos=a+1 if new else None))
    return edits


def _selected(stage, reading):
    if stage == "long_line_retry":
        segments = reading["segments"]
        if not segments:
            raise ValueError("Empty partition")
        return " ".join(segment["text_raw"].strip() for segment in segments)
    index = reading["selected_candidate"]
    if type(index) is not int or not 0 <= index < len(reading["candidates"]):
        raise ValueError("Invalid candidate index")
    return reading["candidates"][index]["text_raw"]


def retry_changes(provenance, raw):
    """Resolve selected rotation and audit every applied stage, including reversions."""
    if not isinstance(provenance, dict) or not any(key in provenance for key in _STAGES):
        return []
    rotation = provenance.get("rotation_clockwise_degrees", 0)
    previous = None
    changes = []
    for stage in _STAGES:
        if stage not in provenance:
            continue
        try:
            readings = provenance[stage]["readings"]
            if not isinstance(readings, list) or not readings:
                raise ValueError("Missing retry evidence")
            matching = [x for x in readings if x.get("rotation_clockwise_degrees", 0) == rotation]
            if not matching:
                continue  # Only another orientation was retried.
            if len(matching) != 1:
                raise ValueError("Ambiguous rotation")
            reading = matching[0]
            if reading["applied"] is False:
                continue
            if reading["applied"] is not True:
                raise ValueError("Invalid decision")
            before, after = reading["baseline"]["text_raw"], _selected(stage, reading)
            if not isinstance(before, str) or not isinstance(after, str):
                raise TypeError("Missing text")
            if previous is not None and previous != before:
                changes.append(dict(stage=stage, error="broken_chain"))
            previous = after
            if unicodedata.normalize("NFC", before) != unicodedata.normalize("NFC", after):
                changes.append(dict(stage=stage, before=before, after=after,
                                    numeric=not preserves_numeric_evidence(before, after),
                                    words=word_changes(before, after)))
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            changes.append(dict(stage=stage, error="invalid_evidence"))
    if previous is not None and previous != raw:
        changes.append(dict(stage="text_raw", error="unlinked_result"))
    return changes
