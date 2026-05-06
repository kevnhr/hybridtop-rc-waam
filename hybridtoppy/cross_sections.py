"""
Advanced cross-section configuration
for reinforced concrete beams with different types of reinforcement
"""
import numpy as np

class CrossSection:
    """
    Class to define cross-sections of structural elements
    """
    def __init__(self, name, thickness=None, width=None, height=None):
        self.name = name
        self.thickness = thickness  # mm - For 2D elements (slabs, walls)
        self.width = width          # mm - For beams
        self.height = height        # mm - For beams
        
    def section_area(self):
        """Calculate area of the concrete section"""
        if self.thickness is not None:
            # 2D element (area per unit length)
            return self.thickness
        elif self.width is not None and self.height is not None:
            # Rectangular beam
            return self.width * self.height
        else:
            raise ValueError("Section dimensions not defined")

class SteelReinforcement:
    """
    Class to define steel reinforcement
    """
    def __init__(self, diameter, num_bars, layout="uniform"):
        self.diameter = diameter          # mm
        self.num_bars = num_bars
        self.layout = layout    # "uniform", "concentrated", "variable"
        
    def total_area(self):
        """Calculate total steel area"""
        bar_area = np.pi * (self.diameter / 2) ** 2
        return bar_area * self.num_bars
    
    def axial_stiffness(self, steel_modulus=200000.0):
        """Calculate axial stiffness EA"""
        return steel_modulus * self.total_area()

# Common predefined configurations
STANDARD_SECTIONS = {
    "slab_200": CrossSection("Slab 200mm", thickness=200),
    "slab_250": CrossSection("Slab 250mm", thickness=250),
    "slab_300": CrossSection("Slab 300mm", thickness=300),
    "beam_30x40": CrossSection("Beam 30x40cm", width=300, height=400),
    "beam_30x50": CrossSection("Beam 30x50cm", width=300, height=500),
    "beam_40x60": CrossSection("Beam 40x60cm", width=400, height=600),
}

STANDARD_REINFORCEMENTS = {
    "light_8": SteelReinforcement(diameter=8, num_bars=4),    # 4φ8
    "light_10": SteelReinforcement(diameter=10, num_bars=4),  # 4φ10
    "medium_12": SteelReinforcement(diameter=12, num_bars=6),   # 6φ12
    "medium_16": SteelReinforcement(diameter=16, num_bars=4),   # 4φ16
    "heavy_16": SteelReinforcement(diameter=16, num_bars=8),  # 8φ16
    "heavy_20": SteelReinforcement(diameter=20, num_bars=6),  # 6φ20
    "very_heavy_25": SteelReinforcement(diameter=25, num_bars=8), # 8φ25
}

def configure_beam_section(beam_type="slab_200", reinforcement_type="medium_16", 
                           concrete_modulus=30000.0, steel_modulus=200000.0):
    """
    Configure beam section with reinforcement
    
    Args:
        beam_type: Section type (key of STANDARD_SECTIONS)
        reinforcement_type: Reinforcement type (key of STANDARD_REINFORCEMENTS)
        concrete_modulus: Concrete elastic modulus (MPa)
        steel_modulus: Steel elastic modulus (MPa)
    
    Returns:
        dict: Complete configuration for FiniteElementStructure
    """
    section = STANDARD_SECTIONS[beam_type]
    reinforcement = STANDARD_REINFORCEMENTS[reinforcement_type]
    
    configuration = {
        'Nu0': 0.2,
        'Ec': concrete_modulus,
        'Et': concrete_modulus * 0.1,  # 10% of compression modulus
        'EA': reinforcement.axial_stiffness(steel_modulus),
        
        # Additional information
        'section_info': {
            'name': section.name,
            'thickness_mm': section.thickness,
            'width_mm': section.width,
            'height_mm': section.height,
            'concrete_area_mm2': section.section_area() if section.width else None
        },
        'reinforcement_info': {
            'diameter_mm': reinforcement.diameter,
            'num_bars': reinforcement.num_bars,
            'total_area_mm2': reinforcement.total_area(),
            'layout': reinforcement.layout
        }
    }
    
    return configuration

def configure_custom_section(thickness_or_width, height=None, 
                                     bar_diameter=16, num_bars=4,
                                     concrete_modulus=30000.0, steel_modulus=200000.0):
    """
    Configure custom section
    
    Args:
        thickness_or_width: Thickness (for slab) or width (for beam) in mm
        height: Beam height in mm (None for slab)
        bar_diameter: Diameter of reinforcement bars in mm
        num_bars: Number of reinforcement bars
        concrete_modulus: Concrete elastic modulus (MPa)
        steel_modulus: Steel elastic modulus (MPa)
    
    Returns:
        dict: Configuration for FiniteElementStructure
    """
    if height is None:
        # Slab
        section = CrossSection("Custom slab", thickness=thickness_or_width)
    else:
        # Beam
        section = CrossSection("Custom beam", width=thickness_or_width, height=height)
    
    reinforcement = SteelReinforcement(bar_diameter, num_bars)
    
    configuration = {
        'Nu0': 0.2,
        'Ec': concrete_modulus,
        'Et': concrete_modulus * 0.1,
        'EA': reinforcement.axial_stiffness(steel_modulus),
        
        'section_info': {
            'type': 'Slab' if height is None else 'Beam',
            'thickness_mm': thickness_or_width if height is None else None,
            'width_mm': thickness_or_width if height is not None else None,
            'height_mm': height,
            'concrete_area_mm2': section.section_area() if height is not None else thickness_or_width
        },
        'reinforcement_info': {
            'diameter_mm': reinforcement.diameter,
            'num_bars': reinforcement.num_bars,
            'total_area_mm2': reinforcement.total_area()
        }
    }
    
    return configuration

def show_available_configurations():
    """Show all available standard configurations"""
    print("=== AVAILABLE STANDARD SECTIONS ===")
    for key, section in STANDARD_SECTIONS.items():
        if section.thickness:
            print(f"{key}: {section.name} (thickness: {section.thickness}mm)")
        else:
            print(f"{key}: {section.name} ({section.width}x{section.height}mm)")
    
    print("\\n=== AVAILABLE STANDARD REINFORCEMENTS ===")
    for key, reinforcement in STANDARD_REINFORCEMENTS.items():
        area = reinforcement.total_area()
        print(f"{key}: {reinforcement.num_bars}φ{reinforcement.diameter} (area: {area:.0f}mm²)")

def calculate_steel_ratio(steel_area_mm2, concrete_area_mm2):
    """
    Calculate steel ratio
    
    Args:
        steel_area_mm2: Steel area in mm²
        concrete_area_mm2: Concrete area in mm²
    
    Returns:
        float: Steel ratio (dimensionless)
    """
    return steel_area_mm2 / concrete_area_mm2

# Example usage for different types of structures
TYPICAL_CONFIGURATIONS = {
    "residential_slab": configure_beam_section("slab_200", "light_10"),
    "commercial_slab": configure_beam_section("slab_250", "medium_12"),
    "secondary_beam": configure_beam_section("beam_30x40", "medium_16"),
    "main_beam": configure_beam_section("beam_40x60", "heavy_20"),
    "important_beam": configure_beam_section("beam_40x60", "very_heavy_25"),
}
