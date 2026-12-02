"""Player assignment, motion estimates and conservative shuttle segmentation."""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
import math

import numpy as np

from src.geometry import NET, WIDTH, project


class Roster:
    def __init__(self, per_half: int):
        self.per_half = per_half
        self.evidence = defaultdict(lambda: deque(maxlen=12))
        self.slots = {}
        self.last = {}

    def update(self, people, calibration, time):
        if calibration is None:
            return [(self.slots[p.track], p, None) for p in people if p.track in self.slots]
        candidates = []
        visible = {p.track for p in people}
        for person in people:
            foot, confidence, source = person.foot()
            world = project(calibration.to_world, [foot])[0]
            if not np.isfinite(world).all():
                continue
            half = int(world[1] >= NET)
            plausible = -.45 <= world[0] <= WIDTH+.45 and -.6 <= world[1] <= 2*NET+.6
            history = self.evidence[person.track]
            history.append((half, plausible, world))
            if person.track not in self.slots and plausible and len(history) >= 4:
                support = sum(side == half and inside for side, inside, _ in history)
                movement = np.linalg.norm(world-history[0][2])
                if support >= 4:
                    candidates.append((support + min(movement, 1)*2, person.track, half, world))
        occupied = set(self.slots.values())
        for _, track, half, world in sorted(candidates, key=lambda row: row[0], reverse=True):
            slots = range(1+half*self.per_half, 1+(half+1)*self.per_half)
            free = next((slot for slot in slots if slot not in occupied), None)
            if free is None:
                for old, slot in list(self.slots.items()):
                    if slot not in slots or old in visible or slot not in self.last:
                        continue
                    last_time, last_world = self.last[slot]
                    gap = time-last_time
                    if .20 < gap < 2 and np.linalg.norm(world-last_world) < .8:
                        free = slot
                        del self.slots[old]
                        break
            if free is not None:
                self.slots[track] = free
                occupied.add(free)
        output = []
        for person in people:
            if person.track in self.slots:
                slot = self.slots[person.track]
                foot, confidence, source = person.foot()
                world = project(calibration.to_world, [foot])[0]
                if not np.isfinite(world).all() or not (-5 < world[0] < WIDTH+5 and -5 < world[1] < 2*NET+5):
                    output.append((slot, person, None))
                    continue
                self.last[slot] = time, world
                output.append((slot, person, (foot, confidence, source, world)))
        return output


def pose_metrics(joints: np.ndarray, threshold: float) -> dict:
    def angle(indices):
        selected = joints[list(indices)]
        if (selected[:, 2] < threshold).any():
            return None
        a, b, c = selected[:, :2]
        u, v = a-b, c-b
        denom = np.linalg.norm(u)*np.linalg.norm(v)
        return float(np.degrees(np.arccos(np.clip(np.dot(u, v)/denom, -1, 1)))) if denom else None

    angles = dict(left_elbow=(5, 7, 9), right_elbow=(6, 8, 10),
                  left_knee=(11, 13, 15), right_knee=(12, 14, 16),
                  left_shoulder=(7, 5, 11), right_shoulder=(8, 6, 12))
    output = {name: angle(indices) for name, indices in angles.items()}
    torso = joints[[5, 6, 11, 12]]
    output["torso_lean"] = None
    if (torso[:, 2] >= threshold).all():
        dx, dy = torso[:2, :2].mean(axis=0)-torso[2:, :2].mean(axis=0)
        output["torso_lean"] = float(np.degrees(np.arctan2(abs(dx), abs(dy))))
    return output


@dataclass
class Movement:
    max_speed: float
    max_gap: float
    previous: tuple | None = None
    previous_raw: np.ndarray | None = None
    speed: float | None = None
    distance: float = 0
    observed: float = 0
    moving: float = 0
    peak: float = 0
    visits: Counter = field(default_factory=Counter)
    zones: Counter = field(default_factory=Counter)
    samples: list = field(default_factory=list)
    trail: deque = field(default_factory=lambda: deque(maxlen=40))

    def update(self, time: float, point: np.ndarray, track: int, segment: int) -> dict:
        raw = point.copy()
        depth = abs(float(point[1])-NET)
        zone = "front" if depth < 2 else "mid" if depth < 4.5 else "rear"
        side = "left" if point[0] < WIDTH/2 else "right"
        center = np.array([WIDTH/2, NET/2 if point[1] < NET else NET*1.5])
        center_distance = float(np.linalg.norm(point-center))
        dt, acceleration, speed = 0, None, None
        if self.previous is not None:
            old_time, old_point, old_track, old_segment, old_zone = self.previous
            delta = time-old_time
            displacement = float(np.linalg.norm(point-self.previous_raw))
            if (0 < delta <= self.max_gap and track == old_track and segment == old_segment
                    and displacement <= self.max_speed*delta + .035):
                dt = delta
                alpha = 1-math.exp(-delta/.09)
                point = old_point + alpha*(point-old_point)
                distance = float(np.linalg.norm(point-old_point))
                if distance < .012:
                    point, distance = old_point, 0
                speed = distance/delta
                acceleration = (speed-self.speed)/delta if self.speed is not None else None
                self.distance += distance
                self.observed += delta
                self.moving += delta if speed > .25 else 0
                self.peak = max(self.peak, speed)
                self.zones.update({zone: delta, side: delta})
                if center_distance < 1.4:
                    self.zones["center"] += delta
                if zone != old_zone:
                    self.visits[zone] += 1
            else:
                self.trail.clear()
        self.previous = time, point, track, segment, zone
        self.previous_raw = raw
        self.speed = speed
        self.samples.append((float(point[0]), float(point[1]), dt))
        self.trail.append(point)
        return dict(speed_mps=speed, acceleration_mps2=acceleration,
                    zone=zone, side=side, center_distance_m=center_distance)

    def summary(self) -> dict:
        return dict(distance_m=self.distance, observed_s=self.observed, moving_s=self.moving,
                    stationary_s=self.observed-self.moving, peak_mps=self.peak if self.observed else None,
                    mean_mps=self.distance/self.observed if self.observed else None,
                    zone_share={key: value/self.observed for key, value in self.zones.items()},
                    zone_entries=dict(self.visits))


class ShuttleTrail:
    def __init__(self, seconds: float):
        self.seconds = seconds
        self.nodes = deque()
        self.rally = 0
        self.shot = 0
        self.last = None
        self.velocity = None
        self.shot_start = None

    def update(self, time, position):
        speed = None
        change = False
        flight_time = None
        while self.nodes and time-self.nodes[0][0] > self.seconds:
            self.nodes.popleft()
        if position is None:
            self.nodes.append((time, None, self.rally, self.shot))
            return dict(status="missing", x=None, y=None, confidence=None, speed_px_s=None,
                        rally=None, shot=None, direction_change=False, flight_time_s=None)
        xy = np.array(position[:2])
        if self.last is None or time-self.last[0] > .40:
            self.rally += 1
            self.shot += 1
            self.shot_start = time
            self.velocity = None
            self.nodes.clear()
        elif time-self.last[0] <= .10:
            velocity = (xy-self.last[1])/(time-self.last[0])
            speed = float(np.linalg.norm(velocity))
            if self.velocity is not None:
                previous = np.linalg.norm(self.velocity)
                if (min(speed, previous) > 100
                        and np.dot(self.velocity, velocity) < -.55*speed*previous):
                    self.shot += 1
                    change = True
                    flight_time = time-self.shot_start
                    self.shot_start = time
            self.velocity = velocity
        else:
            self.velocity = None
        self.last = time, xy
        self.nodes.append((time, xy, self.rally, self.shot))
        return dict(status="detected", x=position[0], y=position[1], confidence=position[2],
                    speed_px_s=speed, rally=self.rally, shot=self.shot,
                    direction_change=change, flight_time_s=flight_time)
