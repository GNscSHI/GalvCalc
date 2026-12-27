# Reproduce the GalvCalc paper figures

Run from the repository root with Python 3.10 or newer:

```bash
python -m pip install -r GalvCalc/paper_figures/figure_requirements.txt
python -m GalvCalc.paper_figures.reproduce --output paper_output
```

This regenerates the ten quantitative panels in the main text as PNG, PDF and
SVG, with plotted coordinates in CSV. Use `--figures 2 4` to select figure
groups. The workflow runs offline and also exports the corresponding Fig. S8c,d and Fig. S10 panels with group 4.

| Panels | Reproduction inputs |
| --- | --- |
| Fig. 2b | Recalculates facet currents and their Wulff average from the final site descriptors and area fractions in `data/wulff_selected_sites.csv`, using the shared calibrated prefactor of 6.0 × 10¹⁰ cm⁻². The listed work functions already include the adopted corrections. Experimental values are in `data/Table_S1_experimental.csv`. |
| Fig. 2c | Uses the prescribed kinetic and area inputs in the original plotting cells. The potential axis is on the SHE scale. |
| Fig. 3a–d | Uses the supplied descriptors and Mg/Fe polarization inputs, including the Fe-specific anodic expression. |
| Fig. 4a,b | Recalculates the polarization curves with the adopted experimental cathodic inputs and replots the digitized experimental curves. |
| Fig. 4c,d | Replots the four supplied Nd/La composition scans and the experimental points. The display smoothing follows the original plotting cells. |

The plotting cells used to draw these panels are retained under
`source_notebooks/`. The structural illustrations and manually assembled
layouts are prepared separately.

The supplementary plots can be regenerated separately:

```bash
python -m GalvCalc.paper_figures.reproduce_site_selection --output paper_output
python -m GalvCalc.paper_figures.reproduce_kinetic_curve --output paper_output
python -m GalvCalc.paper_figures.plot_si_ml --output paper_output
python -m GalvCalc.paper_figures.reproduce_s11 --output paper_output
```

These commands produce Fig. S5(a) with Wulff weighting, the site-level
Fig. S6 without Wulff weighting, Fig. S9 from the saved test predictions, and the Fig. S11 matrix-area sensitivity analysis.
For Fig. S5(a), the color is the adsorption free energy of the selected site
on the facet contributing the most to the weighted phase current.

The worked example remains at
`GalvCalc/examples/galvcalc_demo.ipynb`. Run the regression checks with
`python -m unittest discover -s tests -v`.

## Facet inputs and site selection

- Fig. 2b (also Fig. S5b) reads 32 specified sites from
  `wulff_selected_sites.csv`. It recomputes their currents and the ten phase
  averages. It does not reselect the sites. The origin column refers to
  hydrogen adsorption energies (12 DFT, 20 ML).
- Fig. S5a selects the minimum adsorption free energy within each of the same
  32 facet/termination groups. `s5_site_energies.csv` contains only the 425
  records entering this comparison. DFT values include the original free-energy
  correction (+0.17 eV for MgZn2, +0.19 eV otherwise). ML values already use
  the neutral-slab free-energy convention. Both panels read work functions
  and area fractions exclusively from `wulff_selected_sites.csv`.
- For traceability, `source_row` is the one-based data row excluding the header
  in the [prior input archive](https://github.com/GNscSHI/GalvCalc/tree/2c757bee327a76b40e084d4efe81ec68a3c39eee/GalvCalc/paper_figures/data).
  DFT rows correspond to the adsorption-site table and ML rows to the
  candidate table. Site names can repeat across slab records.
  The archive contains preliminary work functions that differ on six facets
  of Mg17Al12, Mg3Nd, Mg12La and Mg24Y5 and documents the prefactor calibration.
  These earlier work functions do not enter the current calculations.
- Fig. S6 uses the representative site energies in `s6_selected_sites.csv`.
  Figs. 2b, S5 and S6 share the experimental reference in `Table_S1_experimental.csv`.
  Fig. S9 includes only the two plotted models and checks all three matched splits.

## Mg–1La revision

Fig. 4a and Fig. S11 share the inputs in cell 21 of
`source_notebooks/Al_Y_Zn_Nd_La_all.json`. For Mg–1La the exposed Mg12La
fraction is 0.0469, and 0.52 of the remaining matrix is anodic in Fig. 4a.
S11 varies only the anodic share of the matrix at fixed intermetallic areas.
It solves the forward Tafel balance at 300 K, normalizes each current by its
own maximum, and subtracts the corresponding potential. Pure Mg requires
both reactions on the matrix, so both end points are excluded.
The S11 command writes PNG, SVG, PDF and a numerical CSV.

Fig. 4b uses the original Mg, Mg–3Nd and Mg–5Y–0.5Nd digitizations.
The Mg–1La trace in `data/Mg1La_Fig4b_digitized.csv` is an approximate
re-digitization of the revised manuscript panel, based on Campos et al.
(doi:10.1007/978-3-319-48223-1_94, 0.1 M NaCl). Its potentials are already
aligned using pure Mg. No additional Ag/AgCl conversion is applied.
The low-current endpoints of digitized traces are not fitted corrosion potentials.
Fig. 4c,d use the adjusted scans. The additional Yuan et al. point in
Fig. 4c is read from the figure (approximately 20.6 µA/cm² at 3 wt.% Nd).
Fig. S8c,d preserve the paired scans. These scans have separate kinetic
inputs and should not be used to reconstruct the Fig. 4a curves.

Fig. S10a,c use Fig. 4a,b respectively. For Fig. S10b the matrix anodic
shares are 0.26625, 0.7987 and 0.9912 in legend order after pure Mg.
The intermetallic log10 exchange current densities (A/cm²) are −9.177
(Mg3Nd in Mg–3Nd), −8.492 (Mg12La in Mg–1La), and −7.550 and −9.455
(Mg24Y5 and Mg3Nd in Mg–5Y–0.5Nd). The latter Mg3Nd input is specific
to this panel. The code exports both sets of inputs alongside the curves.
