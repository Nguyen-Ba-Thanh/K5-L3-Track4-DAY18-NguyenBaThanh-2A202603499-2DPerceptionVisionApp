"""Run real forward passes for the three downloaded checkpoints."""
import argparse
import json
from pathlib import Path

import torch

from src.detection import Court, People, Shuttle
from src.media import Video
from src.pipeline import ROOT, settings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--at", type=float, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    device = args.device
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(6, torch.get_num_threads()))
    config = settings()
    manifest = json.loads((ROOT/"models/manifest.json").read_text())
    video = Video(args.video)
    image = next(video.frames(args.at)).image
    player = People(ROOT/manifest["player"]["path"], device, config)
    persons = player.predict(image)
    court = Court(ROOT/manifest["court"]["path"], device, config)
    calibration = court.predict(image)
    shuttle = Shuttle(ROOT/manifest["shuttle"]["path"], device, config["shuttle_threshold"])
    from itertools import islice

    frames = [frame.image for frame in islice(video.frames(args.at), shuttle.count)]
    shuttle.set_background([shuttle.prepare(frame) for frame in frames])
    rows = shuttle.predict(frames)
    print(json.dumps(dict(device=device, persons=len(persons), court_valid=calibration is not None,
                          court_error_px=calibration.error_px if calibration else None,
                          shuttle_frames=len(rows), shuttle_detections=sum(row is not None for row in rows))))


if __name__ == "__main__":
    main()
