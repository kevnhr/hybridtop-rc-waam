"""
HybridTopPy 3D - Three-dimensional Topology Optimization Framework
==================================================================

This package extends the 2D hybrid topology optimization framework to 3D,
combining:
- 3D solid elements (tetrahedra/hexahedra) for concrete structures
- 3D bar/truss elements for steel reinforcement
- M-BESO and BESO optimization algorithms

Modules:
--------
- finiteElement3D: 3D finite element analysis with tetrahedral elements
- bars_mbeso_optimizer_3D: M-BESO optimizer adapted for 3D
- mesher3D: 3D mesh generation utilities
- auxiliar3D: Helper functions for 3D computations
- integration3D: Gaussian quadrature and shape functions

Author: PhD Programme - Structural Optimization
Date: January 2026
"""

from .finiteElement3D import FiniteElementStructure3D
from .bars_mbeso_optimizer_3D import BarsOnlyTopMBESO3D, BarsOnlyTopMBESOSteelTarget3D
from .mesher3D import (
    Domain3D, CantileverBeam3D, SimplySupported3D,
    RegularMesher3D, HybridMesher3D
)
from .auxiliar3D import (
    stress_tensor_from_voigt, principal_stresses_3D, von_mises_stress_3D,
    apply_filter_3D_numba, export_to_vtk
)
from .integration3D import (
    gauss_points_tetrahedron, gauss_points_hexahedron,
    shape_functions_tetrahedron, shape_functions_hexahedron,
    stiffness_tetrahedron, stiffness_hexahedron, stiffness_bar_3D,
    constitutive_matrix_3D
)

__version__ = "1.0.0"
__all__ = [
    # FEM
    'FiniteElementStructure3D',
    # Optimization
    'BarsOnlyTopMBESO3D',
    'BarsOnlyTopMBESOSteelTarget3D',
    # Meshing
    'Domain3D', 'CantileverBeam3D', 'SimplySupported3D',
    'RegularMesher3D', 'HybridMesher3D',
    # Auxiliary
    'stress_tensor_from_voigt', 'principal_stresses_3D', 'von_mises_stress_3D',
    'apply_filter_3D_numba', 'export_to_vtk',
    # Integration
    'gauss_points_tetrahedron', 'gauss_points_hexahedron',
    'shape_functions_tetrahedron', 'shape_functions_hexahedron',
    'stiffness_tetrahedron', 'stiffness_hexahedron', 'stiffness_bar_3D',
    'constitutive_matrix_3D',
]
