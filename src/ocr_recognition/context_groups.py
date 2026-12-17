"""Defer at most one margin per line without changing a retained VietOCR tensor."""
from collections import defaultdict
import math

from ocr_text.numeric_guard import preserves_numeric_evidence, protected_numeric_fragments


def schedule(keys, ratios, widths, lengths):
    """Reproduce the stable aspect sort, chunk of four, then width partition."""
    order = sorted(range(len(keys)), key=ratios.__getitem__)
    groups = []
    for start in range(0, len(order), 4):
        by_width = defaultdict(list)
        for offset in order[start:start + 4]:
            by_width[widths[offset]].append(offset)
        groups.extend(by_width.values())

    deferred, reserved = set(), set()
    priority = sorted(range(len(groups)), key=lambda k: widths[groups[k][0]] / len(groups[k]), reverse=True)
    for k in priority:
        group = groups[k]
        lines = {keys[z][0] for z in group}
        if len(lines) != len(group) or lines & reserved:
            continue
        if any(lengths[i] != 5 for i in lines):
            continue
        reserved.update(lines)
        deferred.add(k)
    return groups, deferred


def can_pair(original, candidate):
    """A necessary condition for a vote in _eligible_readings, independent of confidence."""
    from ocr_recognition.line_context import _words

    if len(_words(candidate)) >= len(_words(original)):
        return False
    available = iter(protected_numeric_fragments(original))
    return all(any(value == fragment for value in available) for fragment in protected_numeric_fragments(candidate))


def retry_groups(images, texts, probabilities, predictor, skip_indices):
    """Use the original scorer after resolving independent, same-width GPU groups."""
    from vietocr.tool.translate import resize

    from ocr_recognition.line_context import CONTEXT_RATIOS, RETRY_METHOD, _eligible_readings, add_line_context

    output, result, scores = list(images), list(texts), list(probabilities)
    keys, margins, meta, widths, ratios = [], [], [], [], []
    crops = []
    indices = defaultdict(list)
    dataset = predictor.config["dataset"]
    shape = tuple(dataset[k] for k in ("image_height", "image_min_width", "image_max_width"))
    for i, (image, text, prob) in enumerate(zip(images, texts, probabilities, strict=True)):
        if i in skip_indices or not text.strip() or not 0.6 <= float(prob) < 0.9:
            continue
        seen = set()
        for ratio in CONTEXT_RATIOS:
            pad = max(1, math.ceil(min(image.size) * ratio))
            if pad in seen:
                continue
            seen.add(pad)
            padded, metadata = add_line_context(image, ratio)
            w, h = padded.size
            keys.append((i, len(indices[i])))
            indices[i].append(len(margins))
            margins.append(ratio)
            crops.append(padded)
            meta.append(metadata)
            widths.append(resize(w, h, *shape)[0])
            ratios.append(w / h)
    if not keys:
        return output, result, scores, {}

    groups, deferred = schedule(keys, ratios, widths, {i: len(ids) for i, ids in indices.items()})
    raw = {}

    def stage(units):
        if not units:
            return
        if predictor.options.get("context_prefetch") and sum(map(len, units)) >= 16:
            batches = predictor.prefetch_context(crops, units)
        else:
            batches = (predictor.prepare_batch([crops[z] for z in group]) for group in units)
        try:
            for group, batch in zip(units, batches, strict=True):
                count, buckets, positions = batch
                if (count != len(group) or list(buckets) != [widths[group[0]]]
                        or list(positions.values()) != [list(range(count))]):
                    raise RuntimeError("Unexpected VietOCR width partition")
                strings, values = predictor.predict_prepared(batch, return_prob=True, line_context=True)
                for offset, text, probability in zip(group, strings, values, strict=True):
                    raw[offset] = text, float(probability)
        finally:
            batches.close()

    stage([g for k, g in enumerate(groups) if k not in deferred])
    needed = []
    for k, group in enumerate(groups):
        if k not in deferred:
            continue
        for offset in group:
            i = keys[offset][0]
            if any(can_pair(texts[i], raw[z][0]) for z in indices[i] if z != offset):
                needed.append(group)
                break
    stage(needed)

    audits = {}
    for i, ids in indices.items():
        votes = []
        missed = []
        for z in ids:
            if z not in raw:
                missed.append(z)
                continue
            text, confidence = raw[z]
            votes.append(dict(text_raw=text, confidence=confidence if math.isfinite(confidence) else 0., **meta[z]))
        record = dict(method=RETRY_METHOD, applied=False,
                      baseline=dict(text_raw=texts[i], confidence=float(probabilities[i])),
                      candidates=votes, selected_candidate=None, numeric_disagreement=False,
                      disposition="KEPT_BASELINE")
        audits[i] = record
        if missed:
            if len(missed) != 1 or any(can_pair(texts[i], v["text_raw"]) for v in votes):
                raise RuntimeError("Unproven context omission")
            z = missed[0]
            record["omitted_candidate"] = dict(index=keys[z][1], ratio=margins[z],
                                               padding_pixels=meta[z]["padding_pixels"][0],
                                               reason="NO_COMPATIBLE_PARTNER")
            continue
        eligible = _eligible_readings(texts[i], probabilities[i], votes, ids[0])
        if eligible:
            z, index, confidence = max(eligible)[-1]
            chosen = votes[index]["text_raw"]
            output[i], result[i], scores[i] = crops[z], chosen, confidence
            record.update(applied=True, selected_candidate=index,
                          numeric_disagreement=not preserves_numeric_evidence(texts[i], chosen),
                          disposition="SELECTED_MODEL_READING_REQUIRES_REVIEW")
    return output, result, scores, audits
