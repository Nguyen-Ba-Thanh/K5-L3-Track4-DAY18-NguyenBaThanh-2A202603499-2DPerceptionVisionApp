"""Measure end-to-end throughput, process RAM and device-wide GPU utilization."""
import argparse
import json
from pathlib import Path
from threading import Event, Thread

import psutil
import torch

from src.pipeline import run, settings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), required=True)
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--stop", type=float)
    args = parser.parse_args()
    config = settings()
    config["device"] = args.device
    if args.device != "cpu" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    stopped = Event()
    process = psutil.Process()
    rss, utilization = [], []

    def sample():
        nvml, handle = None, None
        if args.device != "cpu":
            try:
                import pynvml
            except ImportError:
                pass
            else:
                try:
                    pynvml.nvmlInit()
                    nvml = pynvml
                    handle = nvml.nvmlDeviceGetHandleByIndex(0)
                except pynvml.NVMLError:
                    pass
        try:
            while not stopped.is_set():
                rss.append(process.memory_info().rss/2**20)
                if handle is not None:
                    try:
                        utilization.append(nvml.nvmlDeviceGetUtilizationRates(handle).gpu)
                    except nvml.NVMLError:
                        handle = None
                stopped.wait(.2)
        finally:
            if nvml is not None:
                nvml.nvmlShutdown()

    sampler = Thread(target=sample, daemon=True)
    sampler.start()
    try:
        summary = run(args.video, args.output, config, args.start, args.stop)
    finally:
        stopped.set()
        sampler.join()
    summary.update(sampled_peak_rss_mib=max(rss, default=None),
                   gpu_device_mean_util_pct=sum(utilization)/len(utilization) if utilization else None,
                   gpu_util_samples=len(utilization), rss_samples=len(rss))
    result = json.dumps(summary, indent=2)
    (args.output/"benchmark.json").write_text(result+"\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
