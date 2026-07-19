#!/usr/bin/env python3
"""Rebuild the canonical 64-GPU degree figure through its canonical plotter."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path


def load_plotter(repo: Path):
    figures = repo / "oric/microbench/generalized_expander/paper/figures"
    sys.path.insert(0, str(figures))
    path = figures / "plot_acm_baton_comparisons.py"
    spec = importlib.util.spec_from_file_location("baton_acm_degree_plotter", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load canonical plotter: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    plotter = load_plotter(args.repo_root.resolve())
    plotter.FULL_FORWARD = args.summary.resolve()
    plotter.source.DEGREE_COMPARISON = args.comparison.resolve()
    plotter.DEGREE_OUT = args.output_dir.resolve()
    plotter.configure()
    records = plotter.plot_full_moe_degree(
        plotter.full_rows(), combined_aspect=True, large_text=True
    )
    plotter.write_csv("full_moe_size_64_degree_impact.csv", records, plotter.DEGREE_OUT)


if __name__ == "__main__":
    main()
