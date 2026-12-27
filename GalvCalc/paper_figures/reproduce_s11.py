"""Reproduce Fig. S11 from the fixed second-phase areas and kinetics of Fig. 4a."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from .reproduce_original import execute

F_RT = 96485 / (8.314 * 300)


def cases():
    """Read the actual plot call so that both figures use the same alloy inputs."""
    inputs = {}
    def collect(ia, ea, ic, ec, areas, style, alpha, legend, **kwargs):
        inputs[legend[0]] = (6e-23, -2.37, [10**-8.1], ec, [.16, .84], [.77])
        for j, name in enumerate(legend[1:]):
            inputs[name] = (ia[j], ea[j], ic[j], ec, areas[j], [.77, *alpha[j]])
    execute("Al_Y_Zn_Nd_La_all", 21, {"plot_polarization_curve": collect})
    return inputs


def balance(case, x):
    """Tafel balance at matrix anodic share x. Return V vs SCE and A/cm²."""
    ia, ea, ic, ec, areas, alpha = case
    if not len(ic) == len(alpha) == len(areas)-1:
        raise ValueError("Each cathode needs one area and one transfer coefficient")
    x = np.asarray(x, dtype=float)
    matrix = 1 - sum(areas[2:])
    # Keep all intermetallic areas fixed. Only the matrix is repartitioned.
    anode = lambda u: matrix*x*ia*np.exp(1.1*F_RT*(u-ea))
    def cathode(u):
        return sum(area*i*np.exp(-(1-a)*F_RT*(u-ec))
                   for i, a, area in zip(ic, alpha, [matrix*(1-x), *areas[2:]]))
    lo, hi = np.full_like(x, ea), np.full_like(x, ec)
    for _ in range(55):
        mid = (lo + hi)/2
        positive = anode(mid) > cathode(mid)
        lo, hi = np.where(positive, lo, mid), np.where(positive, mid, hi)
    if not np.allclose(anode(mid), cathode(mid), atol=0, rtol=1e-10):
        raise ArithmeticError("Mixed-potential balance failed")
    return mid - .241, anode(mid)


def sweep(case):
    # Pure Mg needs both a matrix anode and a matrix cathode.
    upper = 1.0 if case[4][2:] else .999
    opt = minimize_scalar(lambda x: -balance(case, x)[1], bounds=(.001, upper),
                          method="bounded", options={"xatol": 1e-11})
    star = max((opt.x, upper), key=lambda x: balance(case, x)[1])
    x = np.unique(np.r_[np.arange(1, round(1000*upper)+1)/1000, star])
    e, i = balance(case, x)
    j = i.argmax()
    return pd.DataFrame(dict(matrix_anodic_fraction=x, E_SCE_V=e, i_A_cm2=i,
                             relative_current=i/i[j], shift_mV=1000*(e-e[j])))


def reproduce(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    tables = []
    with plt.rc_context({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 10, "axes.linewidth": .94,
                         "pdf.fonttype": 42, "svg.fonttype": "none"}):
        fig, axes = plt.subplots(1, 2, figsize=(6.51, 2.765))
        fig.subplots_adjust(left=.086, right=.977, bottom=.137, top=.828, wspace=.32)
        axes[1].axhline(0, color=".7", ls="--", lw=.7, zorder=0)
        for (name, case), color in zip(cases().items(), ["#414141","#2874B5","#D46F18","#408F61"]):
            t = sweep(case)
            t.insert(0, "alloy", name)
            tables.append(t)
            j = t.i_A_cm2.idxmax()
            for ax, key in zip(axes, ["relative_current", "shift_mV"]):
                ax.plot(t.matrix_anodic_fraction, t[key], color=color, lw=1.65,
                        label=name.replace("-", "–"))
                ax.plot(t.matrix_anodic_fraction[j], t[key][j], "o", ms=4.8, mew=.95,
                        mec=color, mfc="white", clip_on=False, zorder=6)
        axes[0].set(ylim=(0,1.08), yticks=np.arange(0,1.01,.25))
        axes[0].set_ylabel(r"$i_{\mathrm{corr}}/i_{\mathrm{corr}}^{*}$", fontsize=10.5, labelpad=2)
        axes[1].set(ylim=(-180,140), yticks=np.arange(-150,101,50))
        axes[1].set_ylabel(r"$E_{\mathrm{corr}}-E_{\mathrm{corr}}^{*}$ (mV)", fontsize=10.5, labelpad=2)
        for ax, label in zip(axes, ["(a)", "(b)"]):
            ax.set_xlim(0,1)
            ax.set_xticks(np.linspace(0,1,6))
            ax.tick_params(labelsize=9.3, direction="in", top=True, right=True, length=3.6, width=.85, pad=3)
            ax.set_xlabel("Matrix anodic area fraction", fontsize=10.7, labelpad=2)
            ax.text(-.19,1.02,label,transform=ax.transAxes,fontsize=12.5,fontfamily="sans-serif")
        fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=4,
                   frameon=False,borderaxespad=.06,handlelength=1.7,columnspacing=1.2)
        for ext in ("png","pdf","svg"):
            fig.savefig(output/f"Fig_S11.{ext}",dpi=600,facecolor="white")
        plt.close(fig)
    data = pd.concat(tables, ignore_index=True)
    data.to_csv(output/"Fig_S11.csv",index=False)
    print(data.loc[data.groupby("alloy",sort=False).i_A_cm2.idxmax()].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("paper_output"))
    reproduce(parser.parse_args().output)
