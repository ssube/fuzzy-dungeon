"""A trivial mutable tick counter shared across the sim loop, observers, and bridge."""

from dataclasses import dataclass


@dataclass
class Clock:
    tick: int = 0
