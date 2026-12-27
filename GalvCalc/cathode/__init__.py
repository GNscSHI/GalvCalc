# cathode/__init__.py
"""
GalvCalc.cathode
Cathodic hydrogen evolution module for corrosion studies
"""

from .estimate_ic0 import facet_dependant_property, ic0_mg

__all__ = ["SurfaceProperties", "AdsorptionManager", "facet_dependant_property", "ic0_mg"]


def __getattr__(name):
    # Tabulated paper inputs need neither slabs nor adsorption-site generation.
    if name == "SurfaceProperties":
        from .surfaces import SurfaceProperties
        return SurfaceProperties
    if name == "AdsorptionManager":
        from .hydrogen import AdsorptionManager
        return AdsorptionManager
    raise AttributeError(name)
