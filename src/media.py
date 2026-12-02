"""Streaming video I/O with source presentation timestamps and H.264 output."""
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np


@dataclass(frozen=True)
class Frame:
    index: int
    time: float
    image: np.ndarray


class Video:
    def __init__(self, path: Path):
        self.path = path
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            self.width, self.height = stream.width, stream.height
            self.fps = float(stream.average_rate or 30)
            self.count = stream.frames or None
            self.origin = float((stream.start_time or 0) * stream.time_base)
            self.duration = (float(stream.duration * stream.time_base) if stream.duration
                             else float(container.duration or 0) / av.time_base)

    def frames(self, start: float = 0, stop: float | None = None):
        """Yield decoded frames in presentation order while keeping source indices."""
        with av.open(str(self.path)) as container:
            previous = -1 / self.fps
            for index, decoded in enumerate(container.decode(video=0)):
                timestamp = decoded.time
                timestamp = timestamp - self.origin if timestamp is not None else index / self.fps
                timestamp = max(0.0, timestamp)
                if timestamp <= previous:
                    timestamp = previous + 1 / self.fps
                previous = timestamp
                if stop is not None and timestamp >= stop:
                    break
                if timestamp >= start:
                    yield Frame(index, timestamp, decoded.to_ndarray(format="bgr24"))


class Writer:
    def __init__(self, path: Path, shape: tuple):
        from fractions import Fraction

        self.time_base = Fraction(1, 90000)
        self.origin = None
        self.container = av.open(str(path), "w", options={"movflags": "faststart"})
        self.stream = self.container.add_stream("libx264", rate=30)
        height, width = shape[:2]
        self.stream.width, self.stream.height = width + width % 2, height + height % 2
        self.stream.pix_fmt = "yuv420p"
        self.stream.time_base = self.time_base
        self.stream.codec_context.time_base = self.time_base
        self.stream.options = {"preset": "fast", "crf": "21"}

    def write(self, image: np.ndarray, timestamp: float) -> None:
        if self.origin is None:
            self.origin = timestamp
        frame = av.VideoFrame.from_ndarray(image, format="bgr24")
        frame.pts = round((timestamp-self.origin) / self.time_base)
        frame.time_base = self.time_base
        for packet in self.stream.encode(frame):
            self.container.mux(packet)

    def close(self) -> None:
        try:
            for packet in self.stream.encode():
                self.container.mux(packet)
        finally:
            self.container.close()
