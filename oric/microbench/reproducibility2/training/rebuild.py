#!/usr/bin/env python3
"""Rebuild the canonical main-training figure through its canonical plotter."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path


def load_plotter(repo: Path):
    figures = repo / "oric/microbench/generalized_expander/paper/figures"
    sys.path.insert(0, str(figures))
    path = figures / "plot_acm_baton_comparisons.py"
    spec = importlib.util.spec_from_file_location("baton_acm_plotter", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load canonical plotter: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    plotter = load_plotter(args.repo_root.resolve())
    plotter.FULL_FORWARD = args.summary.resolve()
    plotter.OUT = args.output_dir.resolve()
    canonical_save = plotter.save_pair

    def save_local(fig, stem, output_dir=plotter.OUT):
        return canonical_save(fig, stem, plotter.OUT)

    plotter.save_pair = save_local
    plotter.configure()
    rows = plotter.plot_full_moe(
        plotter.dispatch_rows(),
        plotter.full_rows(),
        large_text=True,
        switch_reference=True,
        annotate_baton_only=True,
        output_stem="full_moe_switch_normalized_breakdown_without_bar_values",
    )
    plotter.write_csv(
        "full_moe_switch_normalized_breakdown.csv", rows, plotter.OUT
    )


if __name__ == "__main__":
    main()
