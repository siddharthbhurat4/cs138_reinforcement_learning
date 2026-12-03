"""
Cliff environment from rl book example 6.6
"""
import numpy as np

TRACK, CLIFF, START, FINISH = 0, 1, 2, 3

# Left track in the figure: 32 rows x 17 columns
CLIFF_GRID = [
    "000000000000",
    "000000000000",
    "000000000000",
    "211111111113",
]



def make_grid(layout):
    """Layout strings (top row first) -> int array indexed grid[y, x], y = 0 at the bottom."""
    if len({len(row) for row in layout}) != 1:
        raise ValueError("all rows of a layout must have the same length")
    grid = np.array([[int(ch) for ch in row] for row in layout], dtype=int)
    return grid[::-1]          # flip so the bottom row of the drawing becomes y = 0