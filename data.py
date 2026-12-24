"""Read the existing XD feature manifests without changing the segment sequence."""

import ast
import csv
from pathlib import Path, PureWindowsPath

import torch
from torch.nn import functional as F
from torch.utils.data import Dataset


class VideoDataset(Dataset):
    def __init__(self, manifest, embedding_root=None):
        with Path(manifest).open(encoding="utf-8-sig", newline="") as handle:
            csv.field_size_limit(10**7)
            self.rows = list(csv.DictReader(handle))
        self.names = [row["video_filename"] for row in self.rows]
        if not self.names or len(set(self.names)) != len(self.names):
            raise ValueError("Expected a nonempty manifest with unique video IDs")
        self.embedding_root = Path(embedding_root) if embedding_root else None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        name = row["video_filename"]
        paths = ast.literal_eval(row["segment_paths"])
        if not isinstance(paths, list) or not paths or len(paths) != int(row["number_of_segments"]):
            raise ValueError(f"{name}: invalid segment path list")
        segments = []
        for value in paths:
            path = Path(value)
            if self.embedding_root is not None:
                parts = PureWindowsPath(value.replace("/", "\\")).parts
                if len(parts) < 3 or parts[-3] != name:
                    raise ValueError(f"{name}: unexpected feature path {value}")
                path = self.embedding_root.joinpath(*parts[-3:])
            record = torch.load(path, map_location="cpu")
            vector = record["embedding"].float()
            start, end = float(record["start"]), float(record["end"])
            if not (0 <= start < end < float("inf")) or vector.ndim != 1:
                raise ValueError(f"{name}: invalid feature record at {path}")
            segments.append((start, end, vector))
        segments.sort(key=lambda item: item[0])
        times = [(start, end) for start, end, _ in segments]
        if any(end > next_start for (_, end), (next_start, _) in zip(times, times[1:])):
            raise ValueError(f"{name}: overlapping feature intervals")
        embeddings = torch.stack([vector for _, _, vector in segments])
        if not torch.isfinite(embeddings).all():
            raise ValueError(f"{name}: nonfinite embeddings")
        label = int(row["label"])
        if label not in range(7):
            raise ValueError(f"{name}: expected an XD class index from 0 to 6")
        return name, F.normalize(embeddings, dim=-1), times, int(label != 0)
