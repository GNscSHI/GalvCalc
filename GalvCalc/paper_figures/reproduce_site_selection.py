"""Reproduce the minimum-adsorption-energy panel of Fig. S5."""
import argparse
from pathlib import Path


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np
import pandas as pd

from GalvCalc.cathode.estimate_ic0 import C0, REFERENCE_WORK_FUNCTION, ic0_mg
from .wulff_exchange import calculate_fig2b
from .reproduce_original import parity_panel

BASE = Path(__file__).resolve().parent
OUTPUT = Path("paper_output")


def calculate():
    reference, adopted = calculate_fig2b()
    sites = pd.read_csv(BASE / "data/s5_site_energies.csv",
                        dtype={"miller_index": str, "termination": str})
    keys = ["phase", "miller_index", "termination", "origin"]
    if sites.duplicated(["origin", "source_row"]).any():
        raise ValueError("Duplicate site input record")
    groups = dict(tuple(sites.groupby(keys, sort=False)))
    if set(groups) != set(adopted[keys].itertuples(index=False, name=None)):
        raise ValueError("Fig. S5 and Fig. 2b require the same facets and origins")
    facet_rows = []
    for row in adopted.itertuples(index=False):
        pool = groups[row.phase, row.miller_index, row.termination, row.origin].copy()
        match = (pool.site == row.site) & np.isclose(pool.G_H_PZC_eV, row.G_H_PZC_eV,
                                                     atol=1e-10, rtol=0)
        if not match.any():
            raise ValueError(f"Missing Fig. 2b site in {row.phase} {row.miller_index}")
        # Use the same termination and work function as the adopted Fig. 2b.
        # Current at each alternative site is evaluated with the same kernel.
        pool["phi_eV"] = row.work_function_eV
        pool["g_eV"] = pool.G_H_PZC_eV - (pool.phi_eV - REFERENCE_WORK_FUNCTION)
        pool["current"] = [
            ic0_mg(g, phi, site_prefactor=C0) for g, phi in zip(pool.G_H_PZC_eV, pool.phi_eV)
        ]
        selected = pool.loc[pool.g_eV.idxmin()]
        facet_rows.append({
            "phase": row.phase, "miller_index": row.miller_index,
            "termination": row.termination, "selected_site": selected.site,
            "source_row": selected.source_row,
            "Fig2b_adopted_site": row.site, "site_candidates": len(pool),
            "origin": row.origin, "G_H_PZC_eV": selected.G_H_PZC_eV,
            "G_H_0_eV": selected.g_eV, "work_function_eV": selected.phi_eV,
            "wulff_fraction": row.wulff_area_fraction, "site_i0_A_cm2": selected.current,
            "weighted_i0_A_cm2": row.wulff_area_fraction * selected.current,
        })

    facets = pd.DataFrame(facet_rows)
    phase_rows = []
    for phase, group in facets.groupby("phase", sort=False):
        dominant = group.loc[group.weighted_i0_A_cm2.idxmax()]
        np.testing.assert_allclose(group.wulff_fraction.sum(), 1, rtol=0, atol=1e-12)
        phase_rows.append({
            "phase": phase,
            "log10_i0_Wulff": np.log10(group.weighted_i0_A_cm2.sum()),
            "dominant_facet": dominant.miller_index, "dominant_site": dominant.selected_site,
            "dominant_G_H_0_eV": dominant.G_H_0_eV,
        })
    phases = pd.DataFrame(phase_rows)
    phases = phases.merge(reference[["phase", "log10_i0_experimental"]], on="phase", validate="many_to_one")
    return phases, facets


# Offsets are in points, independent of the current range in S5(a).
LABEL_OFFSETS = {
    "Mg": (6, 23), "Mg12La": (12, -19), "Mg2Al3": (-8, 11),
    "MgZn2": (-11, -13), "Mg2Ca": (9, -5), "Mg24Y5": (14, -8),
    "Mg3Nd": (-8, -25), "Mg2Si": (-12, 10), "Mg12Ce": (-6, 19),
    "Mg17Al12": (10, 8),
}


def render(phases, out):
    pool = phases.reset_index(drop=True)
    energy = pool.dominant_G_H_0_eV
    low = min(-0.1, np.floor(energy.min() * 10) / 10)
    high = max(0.1, np.ceil(energy.max() * 10) / 10)
    norm = Normalize(vmin=low, vmax=high)
    with plt.rc_context():
        fig = parity_panel(pool, "log10_i0_Wulff", "dominant_G_H_0_eV")
        plt.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "none"})
        ax = fig.axes[0]
        points = ax.collections[0]
        # Keep the three reference colors and center gray at zero energy.
        points.set_cmap(LinearSegmentedColormap.from_list("site_energy", [
            (0, "#A47DC0"), (norm(0), "#CACBD0"), (1, "#38917F"),
        ]))
        points.set_norm(norm)
        points.colorbar.set_ticks(
            np.arange(np.ceil(low / 0.2), np.floor(high / 0.2) + 1) * 0.2
        )
        ax.set(xlim=(-12.5, -4.3), ylim=(min(-13, np.floor(pool.log10_i0_Wulff.min()) - 1), -4.3),
               xticks=(-12, -10, -8, -6), yticks=np.arange(-30, -2, 5))
        for label, row in zip(list(ax.texts), pool.itertuples(index=False)):
            dx, dy = LABEL_OFFSETS[row.phase]
            ax.annotate(label.get_text(), (row.log10_i0_experimental, row.log10_i0_Wulff),
                        xytext=(dx, dy), textcoords="offset points",
                        ha="right" if dx < 0 else "left", va="center",
                        fontproperties=label.get_fontproperties(),
                        color=label.get_color(), zorder=100,
                        arrowprops=dict(arrowstyle="-", color="0.45", lw=0.65,
                                        shrinkA=4, shrinkB=8)
                        if abs(dy) > 15 else None)
            label.remove()
        np.testing.assert_allclose(np.asarray(points.get_offsets()), pool[
            ["log10_i0_experimental", "log10_i0_Wulff"]].to_numpy())
        fig.tight_layout(pad=2.0)
        for extension in ("png", "pdf", "svg"):
            fig.savefig(out / f"FigS5a_Wulff_min_energy.{extension}", dpi=600, bbox_inches="tight")
        plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    phases, facets = calculate()
    args.output.mkdir(parents=True, exist_ok=True)
    render(phases, args.output)
    phases.to_csv(args.output / "FigS5a_phase_points.csv", index=False)
    facets.to_csv(args.output / "FigS5a_facet_sites.csv", index=False)
    print(f"Saved Fig. S5(a) and its data to {args.output.resolve()}")


if __name__ == "__main__":
    main()
