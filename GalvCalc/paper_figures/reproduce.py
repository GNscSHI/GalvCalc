"""Reproduce the quantitative panels of the GalvCalc manuscript offline."""

import argparse
import os
from pathlib import Path

from .reproduce_fig2c import reproduce as fig2c
from .reproduce_original import BASE, fig3, fig4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("paper_output"))
    parser.add_argument("--figures", nargs="+", choices=("2", "3", "4"),
                        default=("2", "3", "4"))
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    directory = Path.cwd()
    try:
        os.chdir(BASE / "data")
        if "2" in args.figures:
            from .wulff_exchange import reproduce as fig2b
            fig2b(output)
            fig2c(output)
        if "3" in args.figures:
            fig3(output)
        if "4" in args.figures:
            fig4(output)
    finally:
        os.chdir(directory)
    print(f"Figure files and plotted coordinates: {output}")


if __name__ == "__main__":
    main()
