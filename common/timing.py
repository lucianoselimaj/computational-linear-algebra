"""Small wall-clock timer shared by the course projects."""
from time import perf_counter


class Timer:
    def __init__(self):
        self.start = None
        self.end = None

    def __enter__(self):
        self.start = perf_counter()
        self.end = None
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.end = perf_counter()

    @property
    def seconds(self):
        if self.start is None:
            raise RuntimeError("Timer has not started")
        stop = self.end if self.end is not None else perf_counter()
        return stop - self.start
