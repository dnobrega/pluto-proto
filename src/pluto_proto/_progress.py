"""Optional progress reporting for terminal and notebook jobs."""

import sys
from contextlib import contextmanager


def _terminal_progress(iterable, total, desc):
    try:
        for count, item in enumerate(iterable, start=1):
            print(f"\r{desc}: {count}/{total}", end="", file=sys.stderr, flush=True)
            yield item
    finally:
        print(file=sys.stderr)


@contextmanager
def progress_items(iterable, *, enabled, total, desc, unit):
    if not enabled:
        yield iterable
        return
    try:
        from tqdm.auto import tqdm
    except ImportError:
        items = _terminal_progress(iterable, total, desc)
        try:
            yield items
        finally:
            items.close()
    else:
        with tqdm(iterable, total=total, desc=desc, unit=unit) as bar:
            yield bar
