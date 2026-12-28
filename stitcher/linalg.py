"""numpy.linalg for more than one thread.

The LAPACK inside Blender 4.0's numpy keeps its workspace in shared memory: two
threads in it at the same time crash Blender, or get wrong numbers. Simulations and
other long jobs run in threads of their own, so everything here takes turns.
Always use this module in place of numpy.linalg; ``norm`` is safe as it is.
"""

import functools
import threading

import numpy as np

_turn = threading.RLock()


def _one_at_a_time(function):
    @functools.wraps(function)
    def call(*args, **options):
        with _turn:
            return function(*args, **options)
    return call


det = _one_at_a_time(np.linalg.det)
eigh = _one_at_a_time(np.linalg.eigh)
inv = _one_at_a_time(np.linalg.inv)
lstsq = _one_at_a_time(np.linalg.lstsq)
polyfit = _one_at_a_time(np.polyfit)
solve = _one_at_a_time(np.linalg.solve)
svd = _one_at_a_time(np.linalg.svd)
