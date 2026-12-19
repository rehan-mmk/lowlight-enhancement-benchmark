"""Collects every enhancement method in one dictionary: name -> function(bgr) -> bgr."""
from __future__ import annotations

from .classical import CLASSICAL_METHODS


def get_methods():
    return dict(CLASSICAL_METHODS)
