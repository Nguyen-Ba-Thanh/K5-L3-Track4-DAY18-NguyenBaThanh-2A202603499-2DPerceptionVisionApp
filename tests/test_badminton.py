from pathlib import Path

import av
import numpy as np
import pytest

from src.analytics import Movement, ShuttleTrail
from src.geometry import CORNERS, POINTS, SNAKE, WORLD, calibrate, from_model, project
from src.media import Video, Writer


def test_canonical_court_schema():
    assert len(POINTS) == len(set(POINTS.values())) == 30
    assert POINTS["near_baseline_doubles_right"] == (6.10,13.40)
    assert POINTS["far_short_service_center"] == (3.05,4.72)


def test_projection_and_model_adapter():
    points = np.float32([[140,80],[480,80],[600,310],[55,310]])
    fit = calibrate(CORNERS,points,(360,640,3),"test")
    assert np.allclose(project(fit.to_world, points), CORNERS, atol=1e-4)
    observed = project(fit.to_image, WORLD[SNAKE])
    input_points = np.column_stack((observed, np.ones(30)))
    input_points[12,:2] += 60
    predicted = from_model(input_points,(360,640,3), .4)
    assert predicted.inliers == 29
    assert np.allclose(project(predicted.to_world, points), CORNERS, atol=1e-4)


def test_reject_collinear():
    with pytest.raises(ValueError, match="spread"):
        calibrate(WORLD[:5], WORLD[:5], (360,640,3), "manual")


def test_movement_rejects_jumps_and_gaps():
    motion = Movement(max_speed=9,max_gap=.25)
    for i in range(8):
        motion.update(i*.1, np.array([1+i*.1, 4]), 1, 1)
    before = motion.distance
    assert .5 < before < .7
    motion.update(.8, np.array([9, 9]), 1, 1)
    motion.update(1.5, np.array([2, 9]), 1, 1)
    motion.update(1.6, np.array([2.1, 9]), 2, 1)
    motion.update(1.7, np.array([2.2, 9]), 2, 2)
    assert motion.summary()["distance_m"] == pytest.approx(before)
    assert motion.summary()["observed_s"] == pytest.approx(.7)


def test_shuttle_gaps_and_reversals():
    trail = ShuttleTrail(.6)
    assert trail.update(0,(10,10,.9))["status"] == "detected"
    trail.update(.03,(30,10,.9))
    assert trail.update(.06,(10,10,.9))["direction_change"]
    assert trail.update(.09,None)["status"] == "missing"
    assert trail.update(.6,(200,10,.9))["rally"] == 2
    assert len(trail.nodes) == 1


def test_variable_rate_output_retains_timestamps(tmp_path: Path):
    path = tmp_path / "test.mp4"
    writer = Writer(path, (95,127,3))
    for timestamp in (2,2.04,2.10,2.13):
        writer.write(np.zeros((95,127,3),np.uint8), timestamp)
    writer.close()
    frames = list(Video(path).frames())
    assert len(frames) == 4
    assert [frame.time for frame in frames] == pytest.approx([0,.04,.10,.13], abs=.002)
    with av.open(str(path)) as container:
        assert container.streams.video[0].codec_context.name == "h264"
