"""Measure whole-call latency for a local PLUTO run."""

import argparse
import json
import os
import platform
import resource
import statistics
from functools import partial
from time import perf_counter

import numpy as np

from pluto_proto import PlutoData


def measure(operation, repeats):
    durations = []
    before = resource.getrusage(resource.RUSAGE_SELF)
    for _ in range(repeats + 1):
        start = perf_counter()
        result = operation()
        durations.append(perf_counter() - start)
        del result
    after = resource.getrusage(resource.RUSAGE_SELF)
    rss_factor = 1 if platform.system() == "Darwin" else 1024
    return {
        "first_call_s": durations[0],
        "repeat_median_s": statistics.median(durations[1:]),
        "repeat_min_s": min(durations[1:]),
        "repeat_max_s": max(durations[1:]),
        "major_faults": after.ru_majflt - before.ru_majflt,
        "input_blocks": after.ru_inblock - before.ru_inblock,
        "process_peak_rss_bytes_so_far": after.ru_maxrss * rss_factor,
    }


def native_sum(data, snap, **options):
    """Traverse the view as well, since building it reads no data."""
    return np.sum(data.get_var("rho", snap, **options), dtype=np.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument("--config")
    parser.add_argument("--snap", type=int)
    parser.add_argument("--memory-mib", type=float, default=256.0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--full", action="store_true", help="Include full 3D temperature and CT cubes"
    )
    parser.add_argument(
        "--aia", nargs="+", help="AIA response names, measured along every active axis"
    )
    parser.add_argument("--engine", choices=("auto", "numpy", "numba"), default="auto")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least one")
    data = PlutoData(args.folder, config=args.config, memory_mib=args.memory_mib)
    snap = args.snap if args.snap is not None else data.snaps[-1]
    print(
        json.dumps(
            {
                "platform": platform.platform(),
                "numpy": np.__version__,
                "snapshot": snap,
                "threads": os.environ.get("NUMBA_NUM_THREADS"),
                "shape": data.shape,
                "memory_mib": args.memory_mib,
                "engine": args.engine,
            }
        ),
        flush=True,
    )
    for axis, n in zip("xyz", data.shape):
        selection = {"i" + axis: n // 2}
        for label, kwargs in (
            ("native", {"units": "code", "dtype": "native"}),
            ("conversion", {"units": "code"}),
            ("scaled", {"units": "cgs"}),
        ):
            operation = (
                partial(native_sum, data, snap, **selection, **kwargs)
                if label == "native"
                else partial(data.get_var, "rho", snap, **selection, **kwargs)
            )
            print(
                json.dumps(
                    {
                        "operation": f"rho_{axis}_{label}",
                        **measure(operation, args.repeats),
                    }
                ),
                flush=True,
            )
    for name in ("tg", "divb_ct"):
        n = data.shape[2]
        roi = {"iz": slice(n // 2, min(n // 2 + 8, n))}
        print(
            json.dumps(
                {
                    "operation": f"{name}_roi",
                    **measure(partial(data.get_var, name, snap, **roi), args.repeats),
                }
            ),
            flush=True,
        )
        if args.full:
            print(
                json.dumps(
                    {
                        "operation": f"{name}_full",
                        **measure(partial(data.get_var, name, snap), args.repeats),
                    }
                ),
                flush=True,
            )
    if args.aia:
        for axis in "xyz"[: data.mesh.dimensions]:
            print(
                json.dumps(
                    {
                        "operation": f"aia_{axis}",
                        **measure(
                            partial(
                                data.integrate_los,
                                args.aia,
                                snap,
                                los=axis,
                                engine=args.engine,
                            ),
                            args.repeats,
                        ),
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
