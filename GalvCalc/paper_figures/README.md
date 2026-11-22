# Reproduce the GalvCalc paper figures

From the repository root, with GalvCalc installed:

```bash
python -m pip install -r GalvCalc/paper_figures/figure_requirements.txt
python -m GalvCalc.paper_figures.reproduce --output paper_output
```

This regenerates the ten quantitative panels in the main text as PNG, PDF and
SVG, with plotted coordinates in CSV. Use `--figures 2 4` to select figure
groups. The workflow runs offline.

| Panels | Reproduction inputs |
| --- | --- |
| Fig. 2b | Recalculates facet currents and their Wulff average from the final site descriptors and area fractions in `data/wulff_selected_sites.csv`, using the shared calibrated prefactor of 6.0 × 10¹⁰ cm⁻². The listed work functions already include the adopted corrections. Experimental values are in `data/Table_S1_experimental.csv`. |
| Fig. 2c | Uses the prescribed kinetic and area inputs in the original plotting cells. The potential axis is on the SHE scale. |
| Fig. 3a–d | Uses the supplied descriptors and Mg/Fe polarization inputs, including the Fe-specific anodic expression. |
| Fig. 4a,b | Recalculates the polarization curves with the adopted experimental cathodic inputs and replots the digitized experimental curves. |
| Fig. 4c,d | Replots the four supplied Nd/La composition scans and the experimental points. The display smoothing follows the original plotting cells. |

The original plotting cells used to draw these panels are retained under
`source_notebooks/`. The structural illustrations and manually assembled
layouts are prepared separately.

The supplementary plots can be regenerated separately:

```bash
python -m GalvCalc.paper_figures.reproduce_site_selection --output paper_output
python -m GalvCalc.paper_figures.reproduce_kinetic_curve --output paper_output
python -m GalvCalc.paper_figures.plot_si_ml --output paper_output
```

These commands produce Fig. S5(a) with Wulff weighting, the site-level
Fig. S6 without Wulff weighting, and Fig. S9 from the saved test predictions.
For Fig. S5(a), the color is the adsorption free energy of the selected site
on the facet contributing the most to the weighted phase current.

The worked example remains at
`GalvCalc/examples/galvcalc_demo.ipynb`. Run the regression checks with
`python -m unittest discover -s tests -v`.
