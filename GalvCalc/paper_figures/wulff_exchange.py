"""Recalculate Fig. 2b from the adopted full-precision facet inputs."""

from functools import reduce
from math import gcd
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from GalvCalc.cathode.estimate_ic0 import C0, REFERENCE_WORK_FUNCTION, ic0_mg
from .reproduce_original import parity_panel

DATA = Path(__file__).resolve().parent / "data"


def formula_key(formula):
    """Canonical composition key for alternate formula orderings."""
    counts = {}
    for element, count in re.findall(r"([A-Z][a-z]*)(\d*)", formula):
        counts[element] = counts.get(element, 0) + int(count or 1)
    divisor = reduce(gcd, counts.values())
    return tuple(sorted((element, count // divisor) for element, count in counts.items()))


def calculate_fig2b():
    facets = pd.read_csv(DATA / "wulff_selected_sites.csv",
                         dtype={"miller_index": str, "termination": str})
    experimental = pd.read_csv(DATA / "Table_S1_experimental.csv")
    weights = facets.groupby("phase").wulff_area_fraction.sum().reindex(experimental.phase)
    if len(weights) != facets.phase.nunique() or not np.allclose(weights, 1, rtol=0, atol=1e-12):
        raise ValueError("Expected a complete set of normalized Wulff facets for each phase.")
    if facets.duplicated(["phase", "miller_index"]).any() or (facets.wulff_area_fraction <= 0).any():
        raise ValueError("Expected one input record per contributing facet.")
    facets["g_eV"] = facets.G_H_PZC_eV - (facets.work_function_eV - REFERENCE_WORK_FUNCTION)
    facets["facet_i0_A_cm2"] = [
        ic0_mg(g, phi, site_prefactor=C0)
        for g, phi in zip(facets.G_H_PZC_eV, facets.work_function_eV)
    ]
    facets["weighted_i0_A_cm2"] = facets.wulff_area_fraction * facets.facet_i0_A_cm2
    groups = facets.groupby("phase")
    experimental["log10_i0_Wulff"] = np.log10(
        groups.weighted_i0_A_cm2.sum().reindex(experimental.phase).to_numpy()
    )
    dominant = facets.loc[groups.weighted_i0_A_cm2.idxmax()].set_index("phase")
    experimental["dominant_contribution_g_eV"] = dominant.loc[experimental.phase, "g_eV"].to_numpy()
    return experimental, facets


def plot_original_style(table, column, output, name):
    figure = parity_panel(table, column, "dominant_contribution_g_eV")
    plt.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "none"})
    ax = figure.axes[0]
    values=np.r_[table.log10_i0_experimental,table[column]]
    low=min(-12.5,np.floor(values.min()*2)/2-.2)
    high=max(-4.5,np.ceil(values.max()*2)/2+.2)
    ax.set(xlim=(low,high),ylim=(low,high))
    # Anchor the original labels to the recalculated points, retaining typography.
    offsets = {'Mg': (.18,.18), 'Mg12La': (.45,-.65),
        'Mg2Al3': (-1.15,-.36), 'MgZn2': (-.55,-.48),
        'Mg2Ca': (.18,-.08), 'Mg24Y5': (.12,.12),
        'Mg3Nd': (.18,-.49), 'Mg2Si': (-1.47,.14),
        'Mg12Ce': (-.85,.36), 'Mg17Al12': (.16,.22)}
    for label, (_, row) in zip(list(ax.texts), table.iterrows()):
        dx,dy=offsets[row.phase]
        x,y=row.log10_i0_experimental+dx,row[column]+dy
        position=(np.clip(x,low+.10,high-.25),np.clip(y,low+.25,high-.25))
        # Short leader lines resolve the two closest points without moving data.
        arrow=dict(arrowstyle='-',color='0.45',lw=.65,shrinkA=4,shrinkB=8) if row.phase in {'Mg12La','Mg2Si'} else None
        ax.annotate(label.get_text(),xy=(row.log10_i0_experimental,row[column]),
            xytext=position,textcoords='data',fontproperties=label.get_fontproperties(),
            color=label.get_color(),ha='left',va='bottom',arrowprops=arrow)
        label.remove()
    coordinates=np.asarray(ax.collections[0].get_offsets(),dtype=float)
    assert np.allclose(coordinates[:,0],table.log10_i0_experimental)
    assert np.allclose(coordinates[:,1],table[column])
    source=table[['phase','log10_i0_experimental','dominant_contribution_g_eV']].copy()
    source['plotted_log10_i0']=coordinates[:,1]
    source['label_x']=[text.get_position()[0] for text in ax.texts]
    source['label_y']=[text.get_position()[1] for text in ax.texts]
    source.to_csv(output/f'{name}_source.csv',index=False)
    figure.tight_layout(pad=2.0)
    for suffix in ['png','pdf','svg']:
        figure.savefig(output/f'{name}.{suffix}',dpi=600,bbox_inches='tight')
    plt.close(figure)


def reproduce(out):
    phases, facets = calculate_fig2b()
    facets.to_csv(out / "Fig2b_facet_currents.csv", index=False)
    plot_original_style(phases, "log10_i0_Wulff", out, "Fig2b")
