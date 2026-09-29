"""Failures exposed by the AsyncSim service boundary."""


class UnstableLayoutError(Exception):
    """A saved evaluation layout cannot be initialized safely."""
