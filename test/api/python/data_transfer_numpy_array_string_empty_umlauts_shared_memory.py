# Data transfer of strings from numpy to DAPHNE, via shared memory.
# Empty strings and umlauts (more than one byte per character in UTF-8).

import numpy as np
from daphne.context.daphne_context import DaphneContext

m1 = np.array(["", "grün", "", "Größe", "Äpfel", ""], dtype=str).reshape(-1, 1)

dctx = DaphneContext()

(dctx.from_numpy(m1, shared_memory=True).print().compute())
