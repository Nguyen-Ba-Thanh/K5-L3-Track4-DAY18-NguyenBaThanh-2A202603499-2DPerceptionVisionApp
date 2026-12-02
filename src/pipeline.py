"""Run the video pipeline and write reproducible analysis artifacts."""
import argparse
import csv
from itertools import islice
import json
import logging
from pathlib import Path
import time

import cv2
import numpy as np
import torch
import yaml

from src.analytics import Movement, Roster, ShuttleTrail, pose_metrics
from src.detection import COCO, Court, People, Shuttle
from src.exports import dump_json, report
from src.geometry import CORNERS, POINTS, calibrate, project
from src.quality import features, load_quality, score
from src.media import Video, Writer
from src.visuals import (blur_faces, draw_court, draw_minimap, draw_player, draw_shuttle,
                         heatmap, label)

ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger(__name__)
LAYERS = ("court", "court_ids", "skeleton", "shuttle", "minimap", "player_trails")


def settings(path: Path = ROOT / "config/default.yaml") -> dict:
    result = yaml.safe_load((ROOT / "config/default.yaml").read_text())
    result.update(yaml.safe_load(path.read_text()) or {})
    if result["players_per_half"] not in (1, 2):
        raise ValueError("Select one or two players per half.")
    return result


def manual_calibration(points: dict, shape: tuple):
    names = list(points)
    return calibrate([POINTS[name] for name in names], list(points.values()), shape, "manual")


def different_view(previous, current, shape):
    a, b = (project(item.to_image, CORNERS) for item in (previous, current))
    return np.linalg.norm(a-b, axis=1).mean() > .035*np.hypot(*shape[:2])


def csv_file(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run(path: Path, output: Path, config: dict, start: float = 0,
        stop: float | None = None, manual: dict | None = None,
        layers: tuple = ("court", "skeleton", "shuttle", "minimap", "player_trails"),
        progress=None) -> dict:
    """Analyze a clipped interval. CSV and JSON timestamps refer to the input timeline."""
    if start < 0 or (stop is not None and stop <= start):
        raise ValueError("Invalid video interval.")
    clock = time.perf_counter
    started = clock()
    video = Video(path)
    output.mkdir(parents=True, exist_ok=True)
    warnings = []
    timings = {"player": 0., "court": 0., "shuttle": 0.}
    device = config["device"]
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(6, torch.get_num_threads()))
    else:
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(torch.device(device))
    model_paths = json.loads((ROOT / "models/manifest.json").read_text())

    def weight(name):
        return ROOT / model_paths[name]["path"]

    people = People(weight("player"), device, config)
    court = shuttle = None
    try:
        court = Court(weight("court"), device, config)
    except Exception as exc:
        warnings.append(f"Court model unavailable: {exc}")
    try:
        shuttle = Shuttle(weight("shuttle"), device, config["shuttle_threshold"])
        if shuttle.mode == "concat":
            duration = min(video.duration, stop) if stop is not None else video.duration
            step = max((duration-start)/40, .15)
            sample_at = start
            samples = []
            for frame in video.frames(start, stop):
                if frame.time >= sample_at:
                    samples.append(shuttle.prepare(frame.image))
                    sample_at = frame.time+step
                if len(samples) == 40:
                    break
            if samples:
                shuttle.set_background(samples)
    except Exception as exc:
        warnings.append(f"Shuttle model unavailable: {exc}")
        shuttle = None

    source = iter(video.frames(start, stop))
    quality = load_quality()
    models = []

    def remember(view, frame):
        probability = score(quality, features(view, frame.image.shape)) if quality else None
        review = view.inliers < 8 or (quality is not None and probability < quality["threshold"])
        if review and "Review court alignment before interpreting metre estimates." not in warnings:
            warnings.append("Review court alignment before interpreting metre estimates.")
        models.append(dict(frame=frame.index, source=view.source, error_px=view.error_px,
                           inliers=view.inliers, quality_score=probability, review=review,
                           image_to_court=view.to_world.tolist(), court_to_image=view.to_image.tolist(),
                           keypoints=view.keypoints()))
    measurements = {}
    roster = Roster(config["players_per_half"])
    trail = ShuttleTrail(config["trail_seconds"])
    frame_count = 0
    view = None
    last_check = -float("inf")
    segment = 0
    duration = 0.
    first_time = 0.
    writer = None
    last_thumbnail = None
    positions, shuttle_rows = [], []
    try:
        while batch := list(islice(source, shuttle.count if shuttle else 1)):
            begin = clock()
            try:
                predictions = shuttle.predict([frame.image for frame in batch]) if shuttle else [None]*len(batch)
            except (RuntimeError, ValueError, cv2.error) as exc:
                warnings.append(f"Shuttle inference stopped: {exc}")
                shuttle = None
                predictions = [None]*len(batch)
            timings["shuttle"] += clock()-begin
            for frame, shuttle_point in zip(batch, predictions):
                image = frame.image
                if writer is None:
                    writer = Writer(output / "annotated.mp4", image.shape)
                    first_time = frame.time
                    if manual:
                        view = manual_calibration(manual, image.shape)
                        remember(view, frame)
                thumbnail = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (48, 27),
                                       interpolation=cv2.INTER_AREA)
                if last_thumbnail is not None and np.mean(cv2.absdiff(thumbnail, last_thumbnail) > 44) > .45:
                    last_check = -float("inf")
                    view = None
                    segment += 1
                    trail.last = None
                    trail.nodes.clear()
                    if manual:
                        warning = "Abrupt scene change. Split the clip and recalibrate the new view."
                        if warning not in warnings:
                            warnings.append(warning)
                last_thumbnail = thumbnail
                if not manual and court and frame.time-last_check >= (config["court_check_seconds"] if view else .5):
                    begin = clock()
                    last_check = frame.time
                    try:
                        candidate = court.predict(image)
                    except (RuntimeError, ValueError, cv2.error) as exc:
                        warnings.append(f"Court inference stopped: {exc}")
                        court = None
                        candidate = None
                    timings["court"] += clock()-begin
                    if candidate and (view is None or different_view(view, candidate, image.shape)):
                        view = candidate
                        segment += 1
                        trail.last = None
                        trail.nodes.clear()
                        remember(view, frame)
                begin = clock()
                detections = people.predict(image)
                timings["player"] += clock()-begin
                selected = roster.update(detections, view, frame.time)
                if config["privacy_blur"]:
                    blur_faces(image, detections)
                if view and ("court" in layers or "court_ids" in layers):
                    draw_court(image, view, "court_ids" in layers)
                active = []
                current = {}
                for slot, person, location in selected:
                    draw_player(image, slot, person, config["joint_confidence"], "skeleton" in layers)
                    row = dict(frame=frame.index, timestamp=frame.time, player_id=slot,
                               track_id=person.track, detection_confidence=person.confidence,
                               bbox=person.box.tolist(), pose_2d=pose_metrics(person.joints, config["joint_confidence"]),
                               keypoints={name: value.tolist() for name,value in zip(COCO,person.joints)})
                    if location is not None:
                        foot, confidence, source_name, world = location
                        side = "near" if world[1] >= 6.70 else "far"
                        movement = measurements.setdefault(slot, Movement(config["max_speed_mps"],
                                                                            config["max_gap_seconds"]))
                        row.update(image_x=float(foot[0]), image_y=float(foot[1]), court_x=float(world[0]),
                                   court_y=float(world[1]), position_source=source_name,
                                   position_confidence=confidence, half=side, calibration_segment=segment)
                        row.update(movement.update(frame.time, world, person.track, segment))
                        active.append(slot)
                        current[slot] = world
                    positions.append(row)
                if config["players_per_half"] == 2:
                    for first, second in ((1, 2), (3, 4)):
                        if first in current and second in current:
                            spacing = float(np.linalg.norm(current[first]-current[second]))
                            for row in positions[-len(selected):]:
                                if row["player_id"] in (first, second):
                                    row["team_spacing_m"] = spacing
                shuttle_rows.append(dict(frame=frame.index, timestamp=frame.time,
                                         **trail.update(frame.time, shuttle_point)))
                if "shuttle" in layers:
                    draw_shuttle(image, trail.nodes, trail.seconds)
                if view and "minimap" in layers:
                    draw_minimap(image, measurements, active, "player_trails" in layers)
                if view is None:
                    label(image, "Court calibration required for player positions", (12, 22))
                label(image, f"{frame.time:.2f} s | source {video.fps:.1f} fps",
                      (12, image.shape[0]-12))
                writer.write(image, frame.time)
                frame_count += 1
                duration = frame.time - first_time
                if progress and (frame_count == 1 or frame_count % 10 == 0):
                    total = (min(stop, video.duration) if stop is not None else video.duration)-start
                    progress(min(.99, (frame.time-start)/max(total, .01)), frame_count)
    finally:
        if writer:
            writer.close()
    if not frame_count:
        raise ValueError("No decodable frames in the selected interval.")
    if not models:
        warnings.append("No valid calibration. Use Manual and mark the court points.")
    if not positions:
        warnings.append("No players could be assigned to the calibrated court.")
    elif len(measurements) < 2*config["players_per_half"] or any(
        movement.observed < .65*duration for movement in measurements.values()
    ):
        warnings.append("Some player tracks have limited coverage. Distances only include observed intervals.")
    if not any(row["status"] == "detected" for row in shuttle_rows):
        warnings.append("No shuttle detections in the selected interval.")
    for player, movement in measurements.items():
        for kind in ("time", "position"):
            cv2.imencode(".png", heatmap(movement.samples, kind == "time"))[1].tofile(
                output / f"heatmap_player_{player}_{kind}.png")
    elapsed = clock()-started
    summary = dict(source=path.name, device=device, frames=frame_count,
                   width=video.width, height=video.height, source_fps=video.fps,
                   source_frame_count=video.count, source_duration_s=video.duration,
                   start_s=first_time, clip_duration_s=duration, elapsed_s=elapsed, processing_fps=frame_count/elapsed,
                   inference_s=timings, player_rows=len(positions),
                   shuttle_detected=sum(row["status"] == "detected" for row in shuttle_rows),
                   peak_allocated_vram_mib=(torch.cuda.max_memory_allocated(device)/2**20
                                            if device != "cpu" else None),
                   players={player: movement.summary() for player,movement in measurements.items()},
                   warnings=warnings)
    (output / "analysis.json").write_text(json.dumps(dict(summary=summary, calibrations=models,
                                                         players=positions, shuttle=shuttle_rows),
                                                   indent=2, allow_nan=False), encoding="utf-8")
    csv_file(output / "players.csv", positions,
             "frame timestamp player_id track_id detection_confidence image_x image_y court_x court_y position_source position_confidence half calibration_segment speed_mps acceleration_mps2 zone side center_distance_m team_spacing_m".split())
    csv_file(output / "shuttle.csv", shuttle_rows, list(shuttle_rows[0]))
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    dump_json(output / "calibration.json", models)
    dump_json(output / "court_keypoints.json",
              [dict(frame=model["frame"], points=model["keypoints"]) for model in models])
    joints = (dict(frame=row["frame"], timestamp=row["timestamp"], player_id=row["player_id"],
                   joint=name, x=key[0], y=key[1], confidence=key[2])
              for row in positions for name,key in row["keypoints"].items())
    csv_file(output / "player_keypoints.csv", joints, "frame timestamp player_id joint x y confidence".split())
    csv_file(output / "shot_events.csv", (row for row in shuttle_rows if row["direction_change"]), list(shuttle_rows[0]))
    segments = {}
    for row in shuttle_rows:
        if row["rally"] is not None:
            stats = segments.setdefault(row["rally"], dict(rally=row["rally"], start_s=row["timestamp"], changes=0))
            stats["end_s"] = row["timestamp"]
            stats["duration_s"] = stats["end_s"]-stats["start_s"]
            stats["changes"] += row["direction_change"]
    csv_file(output / "rally_events.csv", segments.values(), "rally start_s end_s duration_s changes".split())
    report(output, summary)
    if progress:
        progress(1., frame_count)
    return summary


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/latest"))
    parser.add_argument("--config", type=Path, default=ROOT / "config/default.yaml")
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--stop", type=float)
    parser.add_argument("--manual", type=Path, help="JSON mapping canonical names to source image pixels")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda:0"])
    args = parser.parse_args()
    config = settings(args.config)
    if args.device:
        config["device"] = args.device
    manual = json.loads(args.manual.read_text()) if args.manual else None
    summary = run(args.video, args.output, config, args.start, args.stop, manual,
                  progress=lambda fraction, count: print(f"\r{fraction:.0%} | {count} frames", end="", flush=True))
    print("\n" + json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
