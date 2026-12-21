# Data transfer of strings from numpy to DAPHNE, via shared memory.
# Non-square matrix, such that mixed-up rows and columns are detected.

import numpy as np
from daphne.context.daphne_context import DaphneContext

m1 = np.array([["apple", "banana"], ["cherry", "fig"], ["kiwi", "lemon"]], dtype=str)

dctx = DaphneContext()

(dctx.from_numpy(m1, shared_memory=True).print().compute())
