import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# Ensure we can import from the local directory
sys.path.append(os.getcwd())

try:
    from hybridtoppy import matIntFncBar
except ImportError:
    # Fallback if running from a different directory structure or if imports fail
    print("Could not import hybridtoppy.matIntFncBar directly. Attempting to add current directory to path.")
    sys.path.append('.')
    from hybridtoppy import matIntFncBar

def set_paper_style():
    """Sets a formal style suitable for scientific papers."""
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman"] + plt.rcParams["font.serif"]
    plt.rcParams["axes.labelsize"] = 24
    plt.rcParams["axes.titlesize"] = 24
    plt.rcParams["xtick.labelsize"] = 20
    plt.rcParams["ytick.labelsize"] = 20
    plt.rcParams["legend.fontsize"] = 20
    plt.rcParams["lines.linewidth"] = 2
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.5
    plt.rcParams["grid.linestyle"] = "--"

def plot_interpolations():
    set_paper_style()
    
    # Generate density values
    y = np.linspace(0, 1, 1000)
    
    # 1. Linear Interpolation (SIMP with p=1)
    # E = y
    E_linear, _, _, _ = matIntFncBar.simp_penalized(y, p=1)
    
    # 2. Cubic Interpolation (SIMP with p=3)
    # E = y^3
    E_cubic, _, _, _ = matIntFncBar.simp_penalized(y, p=3)
    
    # 3. VTS Interpolation
    # Using default parameters based on code inspection: m=0.2, c=100
    m_vts = 0.2
    c_vts = 50
    E_vts, _, _, _ = matIntFncBar.modified_vts_penalization(y, m=m_vts, c=c_vts)
    
    # Plotting
    plt.figure(figsize=(8, 6))
    
    # Linear - Dash-dot line
    plt.plot(y, E_linear, label=r'Linear ($p=1$)', color='black', linestyle='-.')
    
    # Cubic - Dashed line
    plt.plot(y, E_cubic, label=r'Cubic ($p=3$)', color='blue', linestyle='--')
    
    # VTS - Solid line
    plt.plot(y, E_vts, label=f'VTS ($m={m_vts}, c={c_vts}$)', color='red', linestyle='-')
    
    plt.xlabel(r'Density ($x_t$)')
    plt.ylabel(r'$E(x_t)$') # Interpolated Stiffness 
    # plt.title('Material Interpolation Schemes') # Often papers put title in caption
    
    plt.legend(loc='upper left', frameon=True, framealpha=0.9)
    plt.xlim([0, 1])
    plt.ylim([0, 1.05])
    
    # Add minor ticks
    plt.minorticks_on()
    
    plt.tight_layout()
    
    output_filename = 'material_interpolation_comparison_paper.png'
    output_pdf = 'material_interpolation_comparison_paper.pdf' # Vector format is better for papers
    
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    plt.savefig(output_pdf, format='pdf', bbox_inches='tight')
    
    print(f"Plots saved to {output_filename} and {output_pdf}")

if __name__ == "__main__":
    plot_interpolations()
