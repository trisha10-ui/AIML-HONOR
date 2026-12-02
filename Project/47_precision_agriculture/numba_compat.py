"""Use Numba if it is installed; otherwise fall back to plain Python/NumPy
(same results, just slower). This keeps the project runnable everywhere."""
try:
    from numba import njit, vectorize
    HAS_NUMBA = True
except ImportError:
    import numpy as np
    HAS_NUMBA = False

    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return lambda f: f

    def vectorize(*args, **kwargs):
        return lambda f: np.vectorize(f, otypes=[float])
