from pathlib import Path
import unittest
import numpy as np
from scipy.constants import e,k,h
from GalvCalc.cathode.estimate_ic0 import ic0_mg,C0,LEGACY_C0
from GalvCalc.polarization import corrosion_vs_anode_ratio, ElectrodeParameters as EP, Composition, PolarizationCurvePlotter
from GalvCalc.polarization.area_ratio import AreaRatioAnalyzer,AreaRatioParameters

class ElectrochemistryTests(unittest.TestCase):
    def params(self,**kw):
        return dict(anode_i0=6e-23,anode_equilibrium_potential=-2.37,cathode_i0s=[10**-8.1],cathode_equilibrium_potential=-.61,area_fractions=[1],n_ratios=11,n_potentials=101,**kw)
    def test_reference_scale_and_current_invariance(self):
        she=corrosion_vs_anode_ratio(**self.params(reference_electrode='SHE'))
        sce=corrosion_vs_anode_ratio(**self.params(reference_electrode='SCE'))
        np.testing.assert_allclose(she.corrosion_potentials-sce.corrosion_potentials,.241,atol=1e-12)
        np.testing.assert_allclose(she.corrosion_currents,sce.corrosion_currents,rtol=1e-10,atol=1e-20)
    def test_user_anode_alpha_changes_solution(self):
        a=corrosion_vs_anode_ratio(**self.params(anode_alpha=.4));b=corrosion_vs_anode_ratio(**self.params(anode_alpha=.55))
        self.assertGreater(abs(a.corrosion_potentials[5]-b.corrosion_potentials[5]),.1)
    def test_three_cathodes_charge_balance(self):
        a=EP(6e-23,-2.37,.55,kinetic_form='mg')
        cats=[EP(i,-.61,c,kinetic_form='mg') for i,c in zip([10**-8.1,10**-7.596,10**-8.732],[.77,.633,.606])]
        comp=Composition('YNd',a,cats,[.9374*.5,.9374*.5,.06,.0026]);plot=PolarizationCurvePlotter('SHE');ec,ic=plot.corrosion_point(comp)
        # Independent evaluation of current conservation, including the third cathode.
        f=96485/(8.314*300)
        ia=.9374*.5*6e-23*(np.exp(1.1*f*(ec+2.37))-np.exp(-.9*f*(ec+2.37)))
        cc=sum(area*ep.exchange_current*(np.exp(ep.alpha*f*(ec+.61))-np.exp(-(1-ep.alpha)*f*(ec+.61))) for area,ep in zip(comp.area_ratios[1:],cats))
        self.assertLess(abs(ia+cc)/ic,1e-9)
        scan=corrosion_vs_anode_ratio(6e-23,-2.37,[c.exchange_current for c in cats],-.61,[.9374,.06,.0026],cathode_alphas=[.77,.633,.606],reference_electrode='SHE',n_ratios=3)
        self.assertAlmostEqual(scan.corrosion_potentials[1],ec,places=11)
    def test_historical_kernel(self):
        kt=k*298.15/e
        for g in [-.1,.1]:
            theta=1/(1+np.exp(g/kt));barrier=-1.19*g+.58 if g<0 else .51*g+.72
            factor=1-theta if g<0 else theta
            expected=e*C0*k*298.15/h*factor*np.exp(-barrier/kt)
            self.assertAlmostEqual(ic0_mg(g)/expected,1,places=12)
            self.assertAlmostEqual(ic0_mg(g,site_prefactor=LEGACY_C0)/ic0_mg(g),LEGACY_C0/C0,places=12)
        self.assertTrue(np.isfinite(ic0_mg(100)))
    def test_fe_parameterization(self):
        plot=PolarizationCurvePlotter('SHE');ep=EP(6e-8,-.44,.5,kinetic_form='fe');u=-.3;f=96485/(8.314*300)
        expected=2*.5*6e-8*(np.exp(1.5*f*(u+.44))-np.exp(-.5*f*(u+.44)))
        self.assertAlmostEqual(float(plot._butler_volmer_anode(np.array(u),ep,.5))/expected,1,places=12)
        # Preserve the unchanged demo notebook's historical [1, 1] weights.
        cat=EP(7.9e-8,-.059,.5,kinetic_form='fe')
        legacy=Composition('demo',ep,[cat],[1,1])
        normalized=Composition('normalized',ep,[cat],[.5,.5])
        e1,i1=plot.corrosion_point(legacy);e2,i2=plot.corrosion_point(normalized)
        self.assertAlmostEqual(e1,e2,places=12)
        self.assertAlmostEqual(i1/i2,2,places=12)
    def test_area_analyzer_matches_scan(self):
        p=AreaRatioParameters(6e-23,-2.37,[10**-8.1],-.61,[1],anode_alpha=.48)
        a=AreaRatioAnalyzer('SCE');r,i,u=a.analyze_area_ratio(p,anode_ratio_range=(0,1),n_ratios=11,n_potentials=30)
        b=corrosion_vs_anode_ratio(**self.params(anode_alpha=.48,reference_electrode='SCE'))
        np.testing.assert_allclose(i,b.corrosion_currents,atol=1e-20,rtol=1e-10);np.testing.assert_allclose(u,b.corrosion_potentials,atol=1e-12)
    def test_invalid_reference_and_parameters(self):
        with self.assertRaises(ValueError):corrosion_vs_anode_ratio(**self.params(reference_electrode='wrong'))
        with self.assertRaises(ValueError):corrosion_vs_anode_ratio(**self.params(anode_alpha=0))
    def test_offline_figure_data_available(self):
        from GalvCalc.paper_figures.wulff_exchange import calculate_fig2b
        phases, facets = calculate_fig2b()
        self.assertEqual(len(phases), 10)
        self.assertEqual(len(facets), 32)
        np.testing.assert_allclose(facets.groupby("phase").wulff_area_fraction.sum(), 1.0)
        predicted = phases.set_index("phase").log10_i0_Wulff
        self.assertAlmostEqual(predicted["Mg"], -8.40876404105538, places=10)
        self.assertAlmostEqual(predicted["Mg3Nd"], -9.17657005327424, places=10)
        # Independent analytic Tafel limit for pure Mg, Ra=0.158.
        p=PolarizationCurvePlotter('SHE');c=Composition('Mg',EP(6e-23,-2.37,.55,kinetic_form='mg'),[EP(10**-8.1,-.61,.77,kinetic_form='mg')],[.158,.842]);ee,ii=p.corrosion_point(c)
        f=96485/(8.314*300);aa=1.1*f;bb=.23*f
        analytic=(np.log(.842*10**-8.1/(.158*6e-23))+aa*(-2.37)+bb*(-.61))/(aa+bb)
        self.assertAlmostEqual(ee,analytic,places=9)
    def test_phase_plot_reference_conversion(self):
        import matplotlib.pyplot as plt
        from GalvCalc.polarization import plot_mg_second_phases
        she=plot_mg_second_phases(compositions=[],reference_electrode='SHE',n_points=51)
        sce=plot_mg_second_phases(compositions=[],reference_electrode='SCE',n_points=51)
        np.testing.assert_allclose(she.axes[0].lines[0].get_xdata(),sce.axes[0].lines[0].get_xdata(),rtol=0,atol=0)
        np.testing.assert_allclose(she.axes[0].lines[0].get_ydata()-sce.axes[0].lines[0].get_ydata(),.241,atol=1e-12)
        plt.close(she);plt.close(sce)
if __name__=='__main__':unittest.main(verbosity=2)
