"""Dynamic edge generation and weighted graph attention."""

from .edge_generator import EdgeGenerator
from .gat import WeightedGAT

__all__ = ["EdgeGenerator", "WeightedGAT"]
