# Data transfer of strings from numpy to DAPHNE, via shared memory.
# Strings of very different lengths (1 to 1000 characters).

import numpy as np
from daphne.context.daphne_context import DaphneContext

m1 = np.array(["a", "abcdefghij" * 100, "banana"], dtype=str).reshape(-1, 1)

dctx = DaphneContext()

(dctx.from_numpy(m1, shared_memory=True).print().compute())
