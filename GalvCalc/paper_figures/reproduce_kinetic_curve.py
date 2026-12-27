"""Reproduce the site-level Fig. S6 using the adopted common prefactor."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from GalvCalc.cathode.estimate_ic0 import C0, ic0_mg
from .reproduce_original import DropSave, execute, save

BASE = Path(__file__).resolve().parent
OUTPUT = Path("paper_output")


def reproduce(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(BASE / "data/s6_selected_sites.csv")
    data = data.merge(pd.read_csv(BASE / "data/Table_S1_experimental.csv"),
                      on="phase", validate="one_to_one")
    scope = {
        "exp_i0": data.log10_i0_experimental.to_numpy(),
        "np": np, "pd": pd, "plt": plt, "adjust_text": lambda *args, **kwargs: None,  # The notebook sets every label position manually afterward.
        "cal_G": data.g_eV.to_numpy(),
        "ic0": lambda delta_G, negative=1: (ic0_mg(delta_G, site_prefactor=C0), delta_G),
    }
    np.random.seed(42)
    execute("cal_plot", 7, scope, DropSave())
    execute("cal_plot", 8, scope, DropSave())
    matplotlib.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "none"})
    save(plt.gcf(), out, "FigS6_current_prefactor")
    (out / "FigS6_current_prefactor_parameters.json").write_text(json.dumps({
        "Ctot_cm2": C0,
        "experimental_source": "Table_S1_experimental.csv",
        "plot_cell": "cal_plot cell 8",
        "scatter_x": "Mg-referenced descriptor of the selected highest-current adsorption site",
        "scatter_y": "Experimentally derived phase exchange current density",
        "wulff_weighted": False,
    }, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    reproduce(parser.parse_args().output)
