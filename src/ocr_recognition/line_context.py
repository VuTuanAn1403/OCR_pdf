"""Whitespace context for tightly cropped transformer recognition inputs."""
import math
import re
import unicodedata
from collections import defaultdict
from difflib import SequenceMatcher

from PIL import ImageOps
from ocr_text.numeric_guard import preserves_numeric_evidence, protected_numeric_fragments


METHOD = "vietocr-white-context-v1"
RETRY_METHOD = "vietocr-context-consensus-v1"
CONTEXT_RATIOS = (0.125, 0.2, 0.25, 0.3, 0.4)


def add_line_context(image, ratio=0.2):
    """Keep every source pixel and add context without sampling adjacent lines."""
    padding = max(1, math.ceil(min(image.size) * ratio))
    padded = ImageOps.expand(image, border=padding, fill=(255, 255, 255))
    return padded, {
        "method": METHOD,
        "padding_pixels": [padding] * 4,
        "fill_rgb": [255, 255, 255],
        "source_crop_size": list(image.size),
        "padded_crop_size": list(padded.size),
    }


def _words(text):
    return tuple(re.findall(r"\w+", unicodedata.normalize("NFC", text).casefold()))


def _eligible_readings(original, confidence, candidates, start):
    """Preserve every vote. Defer text matching until a group can qualify."""
    threshold = max(0.9, float(confidence) + 0.025)
    if len(candidates) < 2 or not any(c["confidence"] >= threshold for c in candidates):
        return []
    baseline_words = _words(original)
    # Only memoize the lexical analysis of this line, never an OCR result.
    words = {}
    by_words = defaultdict(list)
    for i, candidate in enumerate(candidates):
        text = candidate["text_raw"]
        if text not in words:
            words[text] = _words(text)
        if len(words[text]) < len(baseline_words):
            by_words[words[text]].append((start + i, i, candidate["confidence"]))
    eligible = []
    original_numbers = None
    for candidate_words, matches in by_words.items():
        if len(matches) < 2:
            continue
        # Punctuation may vary, but accents and exact numeric formats must agree.
        variants = defaultdict(list)
        numbers = {}
        for entry in matches:
            text = candidates[entry[1]]["text_raw"]
            if text not in numbers:
                numbers[text] = tuple(protected_numeric_fragments(text))
            variants[numbers[text]].append(entry)
        for fragments, members in variants.items():
            if len(members) < 2:
                continue
            best = max(members, key=lambda value: value[2])
            if best[2] < threshold:
                continue
            if fragments:
                if original_numbers is None:
                    original_numbers = protected_numeric_fragments(original)
                remaining = iter(original_numbers)
                if not all(any(old == value for old in remaining) for value in fragments):
                    continue
            matched = sum(block.size for block in SequenceMatcher(
                None, baseline_words, candidate_words, autojunk=False).get_matching_blocks())
            # Retain the original tie break including global crop position.
            eligible.append((matched - len(candidate_words), len(members),
                             sum(row[2] for row in members) / len(members), best))
    return eligible


def retry_line_context(images, texts, probabilities, recognize, *, skip_indices=()):
    """Read weak lines with distinct margins; retain baseline unless views agree.

    This selects a complete model reading, never edits or truncates a string.
    Both readings remain in the audit; numeric disagreements require review.
    """
    engine = getattr(recognize, "__self__", None)
    if (getattr(engine, "optimize_context", False) and engine.batch_size == 4 and engine.line_upscale == 1
            and engine._recognizer.options.get("context_group_skip")):
        from ocr_recognition.context_groups import retry_groups
        try:
            return retry_groups(images, texts, probabilities, engine._recognizer, skip_indices)
        except RuntimeError:
            # Restart from full membership. The existing chunk-level OOM policy still applies.
            pass
    result_images, result_texts, result_probs = list(images), list(texts), list(probabilities)
    pending, proposals, contexts = [], [], []
    for index, (image, text, prob) in enumerate(zip(images, texts, probabilities, strict=True)):
        if index in skip_indices:
            continue
        if not text.strip() or not math.isfinite(float(prob)) or not 0.6 <= float(prob) < 0.9:
            continue
        seen = set()
        for ratio in CONTEXT_RATIOS:
            candidate, context = add_line_context(image, ratio)
            padding = context["padding_pixels"][0]
            if padding in seen:
                continue  # Identical pixels must not count as independent votes.
            seen.add(padding)
            pending.append(index)
            proposals.append(candidate)
            contexts.append(context)
    if not proposals:
        return result_images, result_texts, result_probs, {}
    candidate_texts, candidate_probs = recognize(proposals)
    audits, starts = {}, {}
    for offset, (index, text, probability, context) in enumerate(
            zip(pending, candidate_texts, candidate_probs, contexts, strict=True)):
        probability = float(probability)
        probability = probability if math.isfinite(probability) else 0.0
        audit = audits.setdefault(index, {
            "method": RETRY_METHOD, "applied": False,
            "baseline": {"text_raw": texts[index], "confidence": float(probabilities[index])},
            "candidates": [], "selected_candidate": None, "numeric_disagreement": False,
            "disposition": "KEPT_BASELINE",
        })
        starts.setdefault(index, offset)
        audit["candidates"].append({"text_raw": text, "confidence": probability, **context})
    for index, audit in audits.items():
        eligible = _eligible_readings(texts[index], probabilities[index], audit["candidates"], starts[index])
        if not eligible:
            continue
        _, _, _, (offset, candidate_index, confidence) = max(eligible)
        selected = candidate_texts[offset]
        result_images[index], result_texts[index], result_probs[index] = proposals[offset], selected, confidence
        audits[index].update({
            "applied": True, "selected_candidate": candidate_index,
            "numeric_disagreement": not preserves_numeric_evidence(texts[index], selected),
            "disposition": "SELECTED_MODEL_READING_REQUIRES_REVIEW",
        })
    return result_images, result_texts, result_probs, audits
