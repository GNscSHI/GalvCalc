# Reproducing the GalvCalc figures

## Running the scripts

Use Python 3.10 or newer. Run these commands from the repository root.

```bash
python -m pip install -r GalvCalc/paper_figures/figure_requirements.txt
python -m GalvCalc.paper_figures.reproduce --output paper_output
```

The scripts run offline after installation and save PNG, PDF, SVG and CSV files.
Use `--figures 2 4` to select figure groups. Group 4 also exports Figs. S8c,d
and S10. The scripts generate individual panels for assembly in the manuscript.

| Panels | Calculation or data source |
| --- | --- |
| Fig. 2b and Fig. S5b | Phase exchange current densities from Wulff-weighted facet currents |
| Fig. 2c | Mg polarization with a prescribed intermetallic area fraction of 1%, on the SHE scale |
| Fig. 3a–d | Solid-solution descriptors and polarization curves for Fe and Mg |
| Fig. 4a,b | Calculated and experimental polarization curves for Mg and three alloys |
| Fig. 4c,d and Fig. S8c,d | Mg–Nd and Mg–La composition scans |
| Fig. S10 | Polarization curves using experimental and calculated cathodic inputs |

Run the following commands for Figs. S5a, S6, S9 and S11, respectively.

```bash
python -m GalvCalc.paper_figures.reproduce_site_selection --output paper_output
python -m GalvCalc.paper_figures.reproduce_kinetic_curve --output paper_output
python -m GalvCalc.paper_figures.plot_si_ml --output paper_output
python -m GalvCalc.paper_figures.reproduce_s11 --output paper_output
```

## Hydrogen evolution on Mg and its intermetallics

**Figs. 2b and S5.** Both calculations use the work functions and Wulff area
fractions in `data/wulff_selected_sites.csv` and a shared calibrated prefactor
of 6.0 × 10¹⁰ cm⁻². Fig. 2b uses the 32 listed sites across ten phases.
The `origin` column identifies the source of the adsorption energy for each
site (12 DFT calculations and 20 machine-learning estimates).

Fig. S5a selects the lowest adsorption free energy in each of the 32 facet
and termination groups using 425 records in `data/s5_site_energies.csv`.
The DFT free energies include a correction of +0.17 eV for MgZn₂ and
+0.19 eV for the other phases. The predicted values use the same neutral-slab
reference. The color represents the selected site on the facet with the
largest contribution to the phase current.

The pair `origin` and `source_row` identifies a record even when site names
repeat across slabs. Row numbers start at one, excluding the header, in the
[DFT and ML source tables](https://github.com/GNscSHI/GalvCalc/tree/2c757bee327a76b40e084d4efe81ec68a3c39eee/GalvCalc/paper_figures/data).
The work functions used for six facets of Mg₁₇Al₁₂, Mg₃Nd, Mg₁₂La and Mg₂₄Y₅
differ from those in the source tables. The scripts apply the values in
`wulff_selected_sites.csv` directly.

**Fig. S6.** The kinetic curves use the representative site energies in
`data/s6_selected_sites.csv` without Wulff weighting. Figs. 2b, S5 and S6
share the experimental values in `data/Table_S1_experimental.csv`.

**Fig. S9.** The script checks the saved XGB and TabPFN predictions for
three matched 80/20 splits and plots the 206 test sites for seed 42.

## Polarization of Mg alloys

**Figs. 4a and S10.** Cell 21 of `source_notebooks/Al_Y_Zn_Nd_La_all.json`
defines the Fig. 4a inputs. Fig. S10a,c use the curves from Fig. 4a,b.
The table lists the anodic share of the Mg matrix and the intermetallic
exchange current densities for Fig. S10b as log₁₀ values in A cm⁻².

| Alloy | Matrix anodic share in Fig. 4a | Matrix anodic share in Fig. S10b | Intermetallic log₁₀ current in Fig. S10b |
| --- | ---: | ---: | --- |
| Mg–3Nd | 0.35 | 0.26625 | Mg₃Nd −9.177 |
| Mg–1La | 0.52 | 0.7987 | Mg₁₂La −8.492 |
| Mg–5Y–0.5Nd | 0.99 | 0.9912 | Mg₂₄Y₅ −7.550, Mg₃Nd −9.455 |

**Fig. 4b.** The Mg–1La coordinates in `data/Mg1La_Fig4b_digitized.csv`
were digitized from the manuscript panel based on [Campos et al.](https://doi.org/10.1007/978-3-319-48223-1_94)
in 0.1 M NaCl. The potential axis is aligned using pure Mg. The other
three digitized traces are in `data/MgNdLaY.csv`. The low-current endpoints
are graphical estimates and can differ from fitted corrosion potentials.

**Figs. 4c,d and S8c,d.** Fig. 4 shows the composition scans with area
factors of 2 for Mg–Nd and 3 for Mg–La. Fig. S8 also shows the scans
with a factor of 1. The scans use their own kinetic inputs. The Yuan et al.
point at 3 wt.% Nd was read from Fig. 4c (approximately 20.6 µA/cm²).

**Fig. S11.** The calculation varies the anodic share of the matrix at 300 K
while holding kinetics and intermetallic areas fixed at their Fig. 4a values.
For Mg–1La, Mg₁₂La occupies 0.0469 of the total surface. Each curve uses
its own maximum current density and corresponding potential as references.
Pure Mg requires both reactions on the matrix, so the scan excludes both
endpoints for this material.

## Tests and example

Run `python -m unittest discover -s tests -v` from the repository root.
The [example notebook](../examples/galvcalc_demo.ipynb) demonstrates the package workflow.
