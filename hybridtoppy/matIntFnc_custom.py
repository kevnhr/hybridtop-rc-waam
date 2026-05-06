"""
Custom material interpolation functions
with specific elastic moduli for each material
"""
import numpy as np

# Base elastic moduli for each material
E_CONCRETE_BASE = 30000.0    # MPa - Base modulus for concrete
E_STEEL_BASE = 200000.0      # MPa - Base modulus for steel
eps = 1e-4                   # Minimum value to avoid singularities

def simp_concrete(y, penal=3.0):
    """
    SIMP function for continuous elements (concrete)
    with specific elastic modulus
    
    Args:
        y: Design variables (densities)
        penal: SIMP penalization parameter
    
    Returns:
        E: Scaled elastic moduli
        dE/dy: Modulus derivatives
        V: Volume densities
        dV/dy: Volume derivatives
    """
    # SIMP interpolation with specific concrete modulus
    E = eps + (E_CONCRETE_BASE - eps) * (y ** penal)
    V = y
    dEdy = (E_CONCRETE_BASE - eps) * penal * (y ** (penal - 1))
    dVdy = np.ones(np.size(y))
    
    return E, dEdy, V, dVdy

def simp_steel(y, penal=1.0):
    """
    SIMP function for bars (steel)
    with specific elastic modulus
    
    Args:
        y: Design variables (densities)
        penal: Penalization parameter (lower for steel)
    
    Returns:
        E: Scaled elastic moduli
        dE/dy: Modulus derivatives
        V: Volume densities
        dV/dy: Volume derivatives
    """
    # For steel, we use a lower penalization (more linear)
    E = eps + (E_STEEL_BASE - eps) * (y ** penal)
    V = y
    dEdy = (E_STEEL_BASE - eps) * penal * (y ** (penal - 1))
    dVdy = np.ones(np.size(y))
    
    return E, dEdy, V, dVdy

def configure_custom_moduli(E_concrete=30000.0, E_steel=200000.0):
    """
    Configure custom elastic moduli
    
    Args:
        E_concrete: Concrete elastic modulus (MPa)
        E_steel: Steel elastic modulus (MPa)
    """
    global E_CONCRETE_BASE, E_STEEL_BASE
    E_CONCRETE_BASE = E_concrete
    E_STEEL_BASE = E_steel
    
    print("Moduli configured:")
    print(f"  - Concrete: {E_CONCRETE_BASE} MPa")
    print(f"  - Steel: {E_STEEL_BASE} MPa")

# Convenience functions for different concrete types
def simp_concrete_c25():
    """Concrete C25/30 (fck = 25 MPa, Ecm ≈ 31000 MPa)"""
    global E_CONCRETE_BASE
    E_CONCRETE_BASE = 31000.0
    return simp_concrete

def simp_concrete_c30():
    """Concrete C30/37 (fck = 30 MPa, Ecm ≈ 33000 MPa)"""
    global E_CONCRETE_BASE
    E_CONCRETE_BASE = 33000.0
    return simp_concrete

def simp_concrete_c40():
    """Concrete C40/50 (fck = 40 MPa, Ecm ≈ 35000 MPa)"""
    global E_CONCRETE_BASE
    E_CONCRETE_BASE = 35000.0
    return simp_concrete

# Functions for different steel types
def simp_steel_b500s():
    """Steel B500S (fyk = 500 MPa, Es = 200000 MPa)"""
    global E_STEEL_BASE
    E_STEEL_BASE = 200000.0
    return simp_steel

def simp_steel_b400s():
    """Steel B400S (fyk = 400 MPa, Es = 200000 MPa)"""
    global E_STEEL_BASE
    E_STEEL_BASE = 200000.0
    return simp_steel
