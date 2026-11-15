"""Fitness function a: y = sin(x)^2 / x, maximized over [-10, 10]."""

import math

BOUNDS = (-10, 10)        # limits of every variable
VARIABLE_COUNT = 1        # one variable: x


def fitness(*variables):
    """Return sin(x)^2 / x. The limit at x = 0 is 0, so return 0 there."""
    x = variables[0]
    if abs(x) < 1e-12:
        return 0.0
    return math.sin(x) ** 2 / x
