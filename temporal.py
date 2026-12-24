import csv
import json
from collections import defaultdict
from pathlib import Path


def segments_to_events(segments, threshold=0.5, max_gap=0.0):
    selected = sorted(
        (
            {
                "start": float(s["start"]),
                "end": float(s["end"]),
                "score": float(s["score"]),
            }
            for s in segments
            if float(s["score"]) >= threshold
        ),
        key=lambda s: s["start"],
    )

    events = []
    for segment in selected:
        if not events or segment["start"] > events[-1]["end"] + max_gap:
            events.append(segment.copy())
        else:
            events[-1]["end"] = max(events[-1]["end"], segment["end"])
            events[-1]["score"] = max(events[-1]["score"], segment["score"])

    return events


def write_temporal_predictions(scores_csv, output_jsonl, threshold=0.5, max_gap=0.0):
    by_video = defaultdict(list)

    with open(scores_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_video[row["video"]].append({
                "start": float(row["start"]),
                "end": float(row["end"]),
                "score": float(row["score"]),
            })

    output_path = Path(output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        for video, segments in sorted(by_video.items()):
            events = segments_to_events(segments, threshold, max_gap)
            record = {
                "video": video,
                "label": int(bool(events)),
                "segments": sorted(segments, key=lambda s: s["start"]),
                "events": events,
            }
            f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--max-gap", type=float, default=0.0)
    args = parser.parse_args()

    write_temporal_predictions(
        args.scores,
        args.output,
        args.threshold,
        args.max_gap,
    )
