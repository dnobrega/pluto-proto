"""Bounded reuse of intermediate arrays."""

from collections import OrderedDict


class Memo:
    """Keep the most recently used arrays, up to ``limit`` bytes.

    Arrays are shared between recipes, so they are returned read-only.
    """

    def __init__(self, limit):
        self.limit = int(limit)
        self._arrays = OrderedDict()
        self._bytes = 0

    def get(self, key, compute):
        if key in self._arrays:
            self._arrays.move_to_end(key)
            return self._arrays[key]
        values = compute().view()
        values.flags.writeable = False
        if values.nbytes <= self.limit:
            self._arrays[key] = values
            self._bytes += values.nbytes
            while self._bytes > self.limit:
                self._bytes -= self._arrays.popitem(last=False)[1].nbytes
        return values

    def clear(self):
        self._arrays.clear()
        self._bytes = 0
