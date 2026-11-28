"""Mirror coach landmarks. The ONLY mirroring in the project (called from extract.py, coach data only).

The coach faces the player, so the coach's real left arm is on the player's right. After
mirroring, a map's RIGHT wrist is the arm the player raises with their own right hand.
"""

from __future__ import annotations

import numpy as np

from .landmarks import SWAP_PERM


def mirror(world: np.ndarray, vis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Swap every left/right landmark pair and negate x.

    world: (..., 33, 3) world landmarks; vis: (..., 33). Returns new arrays.
    """
    world = np.asarray(world, dtype=float)
    vis = np.asarray(vis, dtype=float)
    out = world[..., SWAP_PERM, :].copy()
    out[..., 0] = -out[..., 0]
    return out, vis[..., SWAP_PERM].copy()
