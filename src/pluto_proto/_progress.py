"""Optional progress reporting for terminal and notebook jobs."""

import sys
from contextlib import contextmanager


@contextmanager
def movie_progress(enabled):
    """Use one display for all phases of a movie."""
    if not enabled:
        yield None
        return
    try:
        from tqdm.auto import tqdm
    except ImportError:
        tqdm = None

    bar = None
    line_width = 0

    def show_line(text):
        nonlocal line_width
        print("\r" + text.ljust(line_width), end="", file=sys.stderr, flush=True)
        line_width = len(text)

    def phase(iterable, *, total, desc, unit):
        nonlocal bar
        if tqdm is None:
            show_line(f"{desc}: 0/{total}")
        elif bar is None:
            bar = tqdm(total=total, desc=desc, unit=unit)
        else:
            bar.set_description(desc, refresh=False)
            bar.unit = unit
            bar.reset(total=total)

        for count, item in enumerate(iterable, start=1):
            yield item
            if bar is None:
                show_line(f"{desc}: {count}/{total}")
            else:
                bar.update()

    try:
        yield phase
    finally:
        if bar is not None:
            bar.close()
        elif line_width:
            print(file=sys.stderr)
