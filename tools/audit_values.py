"""Shared checks for independent numerical replays."""

import math


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare(observed, expected, key="audit"):
    """Compare every host metric against independently computed values."""
    if isinstance(expected, dict):
        for name, value in expected.items():
            compare(observed[name], value, f"{key}.{name}")
    elif isinstance(expected, list):
        require(len(observed) == len(expected), key)
        for i, value in enumerate(expected):
            compare(observed[i], value, f"{key}[{i}]")
    elif isinstance(expected, float):
        require(
            math.isclose(
                observed,
                expected,
                rel_tol=1e-10,
                abs_tol=0 if key.endswith(".p_value") else 1e-12,
            ),
            key,
        )
    else:
        require(observed == expected, key)
