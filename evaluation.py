"""Timestamp decoding and frame- and event-level evaluation."""

import csv
from pathlib import Path


def decode(times, scores, threshold):
    events = []
    for (start, end), score in zip(times, scores):
        if score < threshold:
            continue
        if events and start == events[-1]["end"]:
            events[-1]["end"] = end
            events[-1]["score"] = max(events[-1]["score"], score)
        else:
            events.append({"start": start, "end": end, "score": score})
    return events


def read_annotations(path):
    annotations = {}
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        name, *values = line.split()
        if name.endswith(".mp4"):
            name = name[:-4]
        if name in annotations or not values or len(values) % 2:
            raise ValueError(f"{name}: expected one row with start/end frame pairs")
        frames = [int(value) for value in values]
        pairs = list(zip(frames[::2], frames[1::2]))
        if any(start < 0 or end <= start for start, end in pairs):
            raise ValueError(f"{name}: invalid frame interval")
        annotations[name] = pairs
    return annotations


def read_timebase(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    result = {}
    for row in rows:
        name = row["video_filename"]
        fps, count = float(row["annotation_fps"]), int(row["frame_count"])
        if name in result or not 0 < fps < float("inf") or count < 1:
            raise ValueError(f"{name}: invalid or duplicate timebase")
        result[name] = (fps, count)
    return result


def temporal_iou(a, b):
    overlap = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    return overlap / ((a[1] - a[0]) + (b[1] - b[0]) - overlap)


def event_metrics(predictions, truth, iou_threshold):
    ranked = sorted(predictions, key=lambda event: event[3], reverse=True)
    used = {name: set() for name in truth}
    positive_count = sum(map(len, truth.values()))
    true_positives = 0
    ap = 0.0
    start_error, end_error = [], []
    for rank, (name, start, end, _) in enumerate(ranked, 1):
        eligible = [
            (temporal_iou((start, end), target), index)
            for index, target in enumerate(truth[name]) if index not in used[name]
        ]
        overlap, index = max(eligible, default=(0, -1))
        if overlap >= iou_threshold:
            used[name].add(index)
            true_positives += 1
            ap += true_positives / rank
            a, b = truth[name][index]
            start_error.append(abs(start - a))
            end_error.append(abs(end - b))
    return {
        "ap": ap / positive_count,
        "precision": true_positives / len(ranked) if ranked else 0.0,
        "recall": true_positives / positive_count,
        "matched_start_mae_seconds": sum(start_error) / len(start_error) if start_error else None,
        "matched_end_mae_seconds": sum(end_error) / len(end_error) if end_error else None,
    }


def evaluate(records, annotations, timebase, inclusive_end=False):
    import numpy as np
    from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score

    labels, scores, events, truth = [], [], [], {}
    coverage = 0
    predicted_names = {record["video"] for record in records}
    for record in records:
        name = record["video"]
        fps, count = timebase[name]
        pairs = [(start, end + int(inclusive_end)) for start, end in annotations.get(name, [])]
        if bool(pairs) != bool(record["label"]) or any(end > count for _, end in pairs):
            raise ValueError(f"{name}: label/annotation mismatch or interval outside timebase")
        y = np.zeros(count, dtype=bool)
        p = np.zeros(count, dtype=np.float32)
        for start, end in pairs:
            y[start:end] = True
        for segment in record["segments"]:
            start, end = (min(count, max(0, int(np.ceil(segment[key] * fps)))) for key in ("start", "end"))
            p[start:end] = segment["score"]
            coverage += end - start
        labels.append(y)
        scores.append(p)
        truth[name] = [(start / fps, end / fps) for start, end in pairs]
        for event in record["events"]:
            end = min(event["end"], count / fps)
            if event["start"] < end:
                events.append((name, event["start"], end, event["score"]))
    y, p = np.concatenate(labels), np.concatenate(scores)
    if y.all() or not y.any():
        raise ValueError("Frame evaluation requires both anomalous and normal frames")
    precision, recall, _ = precision_recall_curve(y, p)
    return {
        "videos": len(records),
        "timebase_videos_missing_from_predictions": sorted(set(timebase) - predicted_names),
        "annotated_videos_missing_from_predictions": sorted(set(annotations) - predicted_names),
        "frame_coverage": coverage / len(y),
        "frame_pr_auc": float(auc(recall, precision)),
        "frame_average_precision": float(average_precision_score(y, p)),
        "frame_roc_auc": float(roc_auc_score(y, p)),
        "events_by_tiou": {str(iou): event_metrics(events, truth, iou) for iou in (0.1, 0.3, 0.5)},
    }
