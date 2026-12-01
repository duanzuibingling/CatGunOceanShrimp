"""Fixed hyperparameters of the four selected recipe branches. No trained state."""
import os
from typing import NamedTuple


class Recipe(NamedTuple):
    student_seed: int
    fold_seed: int
    bag_seeds: tuple
    fast: float
    slow: float
    pure_leaves: int


def current():
    name = os.environ.get("ABC_C_RECIPE_BRANCH", "base")
    settings = {
        "base": (None, .18, .035, 9),
        "short": (89, .30, .06, 9),
        "thirteen": (107, .18, .035, 13),
        "long": (125, .10, .02, 9),
    }
    if name not in settings:
        raise ValueError("Unknown configured ensemble branch")
    seed, fast, slow, leaves = settings[name]
    offset = seed or 0
    return Recipe(seed or 116, 811 + offset, tuple(n + offset for n in (811,919,1021)), fast, slow, leaves)
