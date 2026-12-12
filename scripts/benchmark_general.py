"""Measure one CPU session on local JPEGs. No network or bot credentials."""

import argparse
import json
import resource
import sys
import time
from pathlib import Path


def peak():
    return round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1024**2 if sys.platform == "darwin" else 1024),
        1,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", nargs="+", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("data/general.onnx"))
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 17))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    from PIL import Image

    from avito_worker.adapters.images.studio import Studio

    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
    print(json.dumps(dict(baseline_mib=peak(), threads=args.threads)), flush=True)
    start = time.perf_counter()
    model = Studio(args.weights, threads=args.threads, general_only=True)
    print(json.dumps(dict(load_seconds=time.perf_counter() - start, peak_mib=peak())), flush=True)
    for i, path in enumerate(args.photos):
        with Image.open(path) as src:
            im = src.convert("RGB")
        start = time.perf_counter()
        cpu = time.process_time()
        mask = model.mask(im)
        duration = time.perf_counter() - start
        cpu = time.process_time() - cpu
        print(
            json.dumps(
                dict(
                    index=i + 1,
                    seconds=duration,
                    cpu_seconds=cpu,
                    cpu_percent=100 * cpu / duration,
                    peak_mib=peak(),
                )
            ),
            flush=True,
        )
        if args.output:
            mask.save(args.output / f"{path.stem}.png")


if __name__ == "__main__":
    main()
