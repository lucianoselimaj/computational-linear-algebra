"""Reproducible, component-specific random number streams."""
from zlib import crc32

import numpy as np


class SeedManager:
    def __init__(self, master_seed):
        if isinstance(master_seed, bool) or not isinstance(master_seed, (int, np.integer)) or master_seed < 0:
            raise ValueError("master_seed must be a nonnegative integer")
        self.master_seed = int(master_seed)

    def rng(self, key):
        if not isinstance(key, str) or not key:
            raise ValueError("Generator key must be a nonempty string")
        key_code = crc32(key.encode("utf-8")) & 0xFFFFFFFF
        return np.random.default_rng(np.random.SeedSequence([self.master_seed, key_code]))
