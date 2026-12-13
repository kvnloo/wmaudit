"""Make reacher.npz for test_reacher.py: `python make_reacher.py`, after `wmaudit reacher` fetched the training data.

The file has the first five episodes of LeWM's training data for Reacher, as the adapter reads them.
"""

from pathlib import Path

import numpy as np

from wmaudit.benchmarks import reacher

FIVE_EPISODES = Path(__file__).parent / "reacher.npz"

if __name__ == "__main__":
    with np.load(reacher.DATA) as data:
        np.savez_compressed(FIVE_EPISODES, **{name: data[name][:5] for name in ("action", "qpos", "qvel")})
