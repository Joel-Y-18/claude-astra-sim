#!/usr/bin/env python3
"""Compatibility entry point for the canonical TLOS2 Figure-1 builder.

The former version embedded stale TLOS1, B256, and intermediate BATON values.
Keeping a single plotting implementation prevents those result sets from being
silently mixed.
"""

from __future__ import annotations

import runpy
from pathlib import Path


BUILDER = Path(__file__).with_name("build_figure1_revision.py")
runpy.run_path(str(BUILDER), run_name="__main__")
