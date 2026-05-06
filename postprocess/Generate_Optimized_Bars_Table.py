"""
=== TABLA DE RESULTADOS DE BARRAS OPTIMIZADAS ===
Genera tablas detalladas con las barras más importantes,
mostrando longitud, densidad final y volumen de acero.
"""

import numpy as np
import pickle
import sys

# Fix for pickle loading
import hybridmesherpy.hybridmesher as polytrussmesher
sys.modules['polytrussmesher'] = polytrussmesher
sys.modules['polytrussmesher.polytrussmesher'] = polytrussmesher

from hybridtoppy.finiteElement import FiniteElementStructure

# Define CompatibleMesh before loading pickles that may contain it
class CompatibleMesh:
    def __init__(self, Node, Element, Supp, Load, Bars):
        self.Node = Node
        self.Element = Element
        self.Supp = Supp
        self.Load = Load
        self.Bars = Bars
    def get(self):
        return self.Node, self.Element, self.Supp, self.Load, self.Bars

# Add to sys.modules for pickle compatibility
sys.modules['__main__'].CompatibleMesh = CompatibleMesh

print("=" * 100)
print("TABLA DE RESULTADOS - BARRAS DE ACERO OPTIMIZADAS")
print("=" * 100)

# ========================================
# CARGAR RESULTADOS DE OPTIMIZACIÓN
# ========================================
results_file = 'resultsHybridTop_MMA\\Two_load_HybridMesh_Cantilever_C_lvl_1_500x100_480x80_e2_trss16x16_MMA_p_1.pickle'

print(f"\nCargando resultados de: {results_file}")

with open(results_file, 'rb') as f:
    result = pickle.load(f)

# Explorar estructura del resultado
print(f"\nTipo de resultado: {type(result)}")
if hasattr(result, '__dict__'):
    print(f"Atributos disponibles: {list(result.__dict__.keys())}")
elif isinstance(result, dict):
    print(f"Claves disponibles: {list(result.keys())}")
elif isinstance(result, tuple):
    print(f"Tupla con {len(result)} elementos")

# Extraer densidades z2 (barras)
if hasattr(result, 'z2'):
    z2_final = np.array(result.z2)
elif isinstance(result, dict) and 'z2' in result:
    z2_final = np.array(result['z2'])
elif isinstance(result, tuple):
    # Intentar encontrar el array de densidades
    for i, item in enumerate(result):
        if isinstance(item, np.ndarray) and len(item) > 100:
            print(f"  Elemento {i}: array de tamaño {len(item)}")
    z2_final = result[1] if len(result) > 1 else result[0]  # Ajustar según estructura
else:
    print("No se pudo extraer z2. Explorando contenido...")
    print(result)
    exit()

print(f"\nDensidades z2 cargadas: {len(z2_final)} barras")

# ========================================
# CARGAR MALLA PARA OBTENER GEOMETRÍA
# ========================================
base_mesh_file = 'HybridMesh_Cantilever_C_lvl_1_500x100_480x80_e2_trss16x16'
hybrid_mesh_file = f'savedMeshersHybridMesher_new\\{base_mesh_file}.pickle'

pickle_in = open(hybrid_mesh_file, 'rb')   
hybrid_result = pickle.load(pickle_in)  
pickle_in.close()

Node, Element, Supp, Load, Bars = hybrid_result.get()

if isinstance(Element, list):
    Element = [np.array(elem, dtype=int) for elem in Element]
if isinstance(Bars, list):
    Bars = np.array(Bars, dtype=int)

malha = CompatibleMesh(Node, Element, Supp, Load, Bars)

# ========================================
# PARÁMETROS
# ========================================
beam_thickness = 100  # [mm]
beam_length = 500.0   # [mm]
beam_depth = 100.0    # [mm]

bar_diameter = 10.0   # [mm]
bar_area = np.pi * (bar_diameter / 2) ** 2  # [mm²]
num_equivalent_bars = 2
total_steel_area = bar_area * num_equivalent_bars  # [mm²]

max_steel_fraction = 2.0 / 100  # 2%
V_fs = 0.8
target_steel_fraction = max_steel_fraction * V_fs  # 1.6%

concrete_modulus = 22000 * ((40 + 8)/10) ** 0.3
tension_modulus = 0.01 * concrete_modulus
steel_modulus = 200 * 1000
poisson = 0.2

# Crear estructura FEM para obtener longitudes
fem = FiniteElementStructure(
    malha,
    Nu0=poisson,
    Ec=concrete_modulus,
    Et=tension_modulus,
    Es=steel_modulus,
    As=total_steel_area,
    thickness=beam_thickness
)

LenBars = fem.LenBars
volume_concrete = beam_length * beam_depth * beam_thickness

# ========================================
# ANÁLISIS DE BARRAS ACTIVAS
# ========================================
print(f"\n{'='*100}")
print("RESUMEN GENERAL DE LA OPTIMIZACIÓN")
print("=" * 100)

# Identificar barras con longitud > 0
idx_nonzero = np.where(LenBars > 0)[0]
n_real_bars = len(idx_nonzero)

# Estadísticas de densidades
print(f"\n   Total de barras en malla: {len(z2_final)}")
print(f"   Barras con longitud > 0: {n_real_bars}")
print(f"   Barras con longitud = 0: {len(z2_final) - n_real_bars}")

print(f"\n   Estadísticas de densidad (todas las barras):")
print(f"   - Mínimo: {np.min(z2_final):.6f}")
print(f"   - Máximo: {np.max(z2_final):.6f}")
print(f"   - Promedio: {np.mean(z2_final):.6f}")
print(f"   - Desv. Est.: {np.std(z2_final):.6f}")

# Solo barras reales
z2_real = z2_final[idx_nonzero]
print(f"\n   Estadísticas de densidad (solo barras reales, L>0):")
print(f"   - Mínimo: {np.min(z2_real):.6f}")
print(f"   - Máximo: {np.max(z2_real):.6f}")
print(f"   - Promedio: {np.mean(z2_real):.6f}")
print(f"   - Desv. Est.: {np.std(z2_real):.6f}")

# Clasificación por umbrales
thresholds = [0.001, 0.01, 0.1, 0.3, 0.5, 0.7, 0.9]
print(f"\n   Distribución de densidades (barras reales):")
for t in thresholds:
    count = np.sum(z2_real >= t)
    print(f"   - z >= {t:.3f}: {count} barras ({count/n_real_bars*100:.1f}%)")

# ========================================
# CÁLCULO DE VOLUMEN FINAL
# ========================================
print(f"\n{'='*100}")
print("CÁLCULO DE VOLUMEN FINAL DE ACERO")
print("=" * 100)

V_steel_final = np.sum(LenBars * z2_final) * total_steel_area
steel_fraction_final = V_steel_final / volume_concrete

print(f"\n   Formula: V_steel = Sum(L_i x z_i) x A_s")
print(f"\n   Parámetros:")
print(f"   - Área de acero total: {total_steel_area:.4f} mm²")
print(f"   - Volumen de hormigón: {volume_concrete:.0f} mm³")
print(f"   - Fracción objetivo: {target_steel_fraction*100:.2f}%")
print(f"\n   Resultados:")
print(f"   - Volumen de acero final: {V_steel_final:.4f} mm³")
print(f"   - Fracción de acero alcanzada: {steel_fraction_final*100:.4f}%")
print(f"   - Error vs objetivo: {abs(steel_fraction_final - target_steel_fraction)*100:.4f}%")

# ========================================
# TABLA DETALLADA DE BARRAS ACTIVAS (ordenadas por densidad)
# ========================================
print(f"\n{'='*100}")
print("TABLA DETALLADA: BARRAS ACTIVAS ORDENADAS POR DENSIDAD")
print("=" * 100)

# Crear datos para la tabla
bar_data = []
for idx in idx_nonzero:
    L = LenBars[idx]
    z = z2_final[idx]
    n1, n2 = Bars[idx, 0], Bars[idx, 1]
    x1, y1 = Node[n1, 0], Node[n1, 1]
    x2, y2 = Node[n2, 0], Node[n2, 1]
    V = L * z * total_steel_area
    
    # Calcular dirección
    dx = x2 - x1
    dy = y2 - y1
    angle = np.arctan2(dy, dx) * 180 / np.pi
    
    # Clasificar tipo de barra
    if abs(angle) < 5 or abs(angle) > 175:
        bar_type = "Horizontal"
    elif abs(abs(angle) - 90) < 5:
        bar_type = "Vertical"
    else:
        bar_type = "Diagonal"
    
    bar_data.append({
        'idx': idx,
        'n1': n1,
        'n2': n2,
        'x1': x1,
        'y1': y1,
        'x2': x2,
        'y2': y2,
        'L': L,
        'z': z,
        'V': V,
        'angle': angle,
        'type': bar_type
    })

# Ordenar por densidad descendente
bar_data_sorted = sorted(bar_data, key=lambda x: x['z'], reverse=True)

# Imprimir tabla
print(f"\n   {'#':<4} {'Idx':<6} {'Nodo1':<7} {'Nodo2':<7} {'Long(mm)':<12} {'Densidad':<12} {'Volumen(mm³)':<15} {'Tipo':<12} {'Ángulo(°)':<10}")
print("   " + "-" * 105)

total_V = 0
for i, bar in enumerate(bar_data_sorted):
    total_V += bar['V']
    print(f"   {i+1:<4} {bar['idx']:<6} {bar['n1']:<7} {bar['n2']:<7} {bar['L']:<12.4f} {bar['z']:<12.6f} {bar['V']:<15.4f} {bar['type']:<12} {bar['angle']:<10.2f}")

print("   " + "-" * 105)
print(f"   {'TOTAL':<4} {'':<6} {'':<7} {'':<7} {np.sum([b['L'] for b in bar_data_sorted]):<12.4f} {'':<12} {total_V:<15.4f}")

# ========================================
# RESUMEN DE BARRAS MÁS IMPORTANTES
# ========================================
print(f"\n{'='*100}")
print("BARRAS MÁS IMPORTANTES (Top 20 por densidad)")
print("=" * 100)

top_n = min(20, len(bar_data_sorted))
top_bars = bar_data_sorted[:top_n]

print(f"\n   {'Rank':<6} {'Longitud(mm)':<15} {'Densidad':<12} {'Volumen(mm³)':<18} {'Tipo':<12} {'Posición (X1,Y1)-(X2,Y2)'}")
print("   " + "-" * 95)

for i, bar in enumerate(top_bars):
    pos = f"({bar['x1']:.1f},{bar['y1']:.1f})-({bar['x2']:.1f},{bar['y2']:.1f})"
    print(f"   {i+1:<6} {bar['L']:<15.4f} {bar['z']:<12.6f} {bar['V']:<18.4f} {bar['type']:<12} {pos}")

# Volumen acumulado del top
vol_top = sum([b['V'] for b in top_bars])
print(f"\n   Volumen acumulado Top {top_n}: {vol_top:.4f} mm³ ({vol_top/V_steel_final*100:.2f}% del total)")

# ========================================
# RESUMEN POR TIPO DE BARRA
# ========================================
print(f"\n{'='*100}")
print("RESUMEN POR TIPO DE BARRA")
print("=" * 100)

bar_types = ['Horizontal', 'Vertical', 'Diagonal']
for btype in bar_types:
    bars_of_type = [b for b in bar_data if b['type'] == btype]
    if len(bars_of_type) > 0:
        total_L = sum([b['L'] for b in bars_of_type])
        total_V = sum([b['V'] for b in bars_of_type])
        avg_z = np.mean([b['z'] for b in bars_of_type])
        max_z = max([b['z'] for b in bars_of_type])
        min_z = min([b['z'] for b in bars_of_type])
        
        print(f"\n   {btype}:")
        print(f"   - Cantidad: {len(bars_of_type)} barras")
        print(f"   - Longitud total: {total_L:.4f} mm")
        print(f"   - Volumen total: {total_V:.4f} mm³ ({total_V/V_steel_final*100:.2f}%)")
        print(f"   - Densidad: min={min_z:.6f}, max={max_z:.6f}, prom={avg_z:.6f}")

# ========================================
# TABLA RESUMEN FINAL
# ========================================
print(f"\n{'='*100}")
print("TABLA RESUMEN FINAL")
print("=" * 100)

print(f"""
╔══════════════════════════════════════════════════════════════════════════════════╗
║                        RESULTADOS DE OPTIMIZACIÓN MMA                            ║
╠══════════════════════════════════════════════════════════════════════════════════╣
║ PARÁMETROS DE LA ESTRUCTURA                                                      ║
╠═══════════════════════════════════════╦══════════════════════════════════════════╣
║ Longitud de viga                      ║ {beam_length:<41.1f}║
║ Altura de viga                        ║ {beam_depth:<41.1f}║
║ Espesor (fuera del plano)             ║ {beam_thickness:<41.1f}║
║ Volumen de hormigón                   ║ {volume_concrete:<41.0f}║
╠═══════════════════════════════════════╬══════════════════════════════════════════╣
║ PARÁMETROS DEL ACERO                                                             ║
╠═══════════════════════════════════════╬══════════════════════════════════════════╣
║ Diámetro de barra                     ║ φ{bar_diameter:<40.1f}║
║ Área por barra                        ║ {bar_area:<41.4f}║
║ Número de barras equivalentes         ║ {num_equivalent_bars:<41d}║
║ Área total de acero por elemento      ║ {total_steel_area:<41.4f}║
╠═══════════════════════════════════════╬══════════════════════════════════════════╣
║ RESTRICCIONES                                                                    ║
╠═══════════════════════════════════════╬══════════════════════════════════════════╣
║ Fracción máxima de acero              ║ {max_steel_fraction*100:<40.2f}%║
║ Factor de reducción V_fs              ║ {V_fs:<41.2f}║
║ Fracción objetivo                     ║ {target_steel_fraction*100:<40.2f}%║
╠═══════════════════════════════════════╬══════════════════════════════════════════╣
║ RESULTADOS                                                                       ║
╠═══════════════════════════════════════╬══════════════════════════════════════════╣
║ Total barras en malla                 ║ {len(z2_final):<41d}║
║ Barras activas (L > 0)                ║ {n_real_bars:<41d}║
║ Volumen de acero final                ║ {V_steel_final:<41.4f}║
║ Fracción de acero alcanzada           ║ {steel_fraction_final*100:<40.4f}%║
║ Error vs objetivo                     ║ {abs(steel_fraction_final - target_steel_fraction)*100:<40.4f}%║
╚═══════════════════════════════════════╩══════════════════════════════════════════╝
""")

# ========================================
# EXPORTAR A CSV (OPCIONAL)
# ========================================
print(f"\n{'='*100}")
print("EXPORTANDO DATOS")
print("=" * 100)

# Crear DataFrame y exportar
import csv

csv_filename = 'resultsHybridTop_MMA/optimized_bars_table.csv'
with open(csv_filename, 'w', newline='') as csvfile:
    fieldnames = ['Rank', 'Index', 'Node1', 'Node2', 'X1', 'Y1', 'X2', 'Y2', 
                  'Length_mm', 'Density', 'Volume_mm3', 'Type', 'Angle_deg']
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    
    writer.writeheader()
    for i, bar in enumerate(bar_data_sorted):
        writer.writerow({
            'Rank': i+1,
            'Index': bar['idx'],
            'Node1': bar['n1'],
            'Node2': bar['n2'],
            'X1': bar['x1'],
            'Y1': bar['y1'],
            'X2': bar['x2'],
            'Y2': bar['y2'],
            'Length_mm': bar['L'],
            'Density': bar['z'],
            'Volume_mm3': bar['V'],
            'Type': bar['type'],
            'Angle_deg': bar['angle']
        })

print(f"\n   Tabla exportada a: {csv_filename}")

print(f"\n{'='*100}")
print("ANÁLISIS COMPLETADO")
print("=" * 100)
