# -*- coding: utf-8 -*-
"""
=== ANALISIS DETALLADO DE BARRAS OPTIMIZADAS ===
Archivo: Two_load_HybridMesh_Cantilever_C_lvl_1_500x100_480x80_e2_trss16x16_MMA_p_1.pickle
"""

import numpy as np
import pickle
import sys
import csv

# Fix for pickle loading
import hybridmesherpy.hybridmesher as polytrussmesher
sys.modules['polytrussmesher'] = polytrussmesher
sys.modules['polytrussmesher.polytrussmesher'] = polytrussmesher

from hybridtoppy.finiteElement import FiniteElementStructure

# Define CompatibleMesh before loading pickles
class CompatibleMesh:
    def __init__(self, Node, Element, Supp, Load, Bars):
        self.Node = Node
        self.Element = Element
        self.Supp = Supp
        self.Load = Load
        self.Bars = Bars
    def get(self):
        return self.Node, self.Element, self.Supp, self.Load, self.Bars

sys.modules['__main__'].CompatibleMesh = CompatibleMesh

print("=" * 100)
print("ANALISIS DETALLADO DE BARRAS DE ACERO OPTIMIZADAS")
print("=" * 100)

# ========================================
# CARGAR RESULTADOS DE OPTIMIZACION
# ========================================
results_file = 'resultsHybridTop_MMA/Two_load_HybridMesh_Cantilever_C_lvl_1_500x100_480x80_e2_trss16x16_MMA_p_2.pickle'

print(f"\nArchivo de resultados: {results_file}")

with open(results_file, 'rb') as f:
    result = pickle.load(f)

print(f"Tipo de resultado: {type(result)}")
print(f"Atributos: {list(result.__dict__.keys())}")

z2_final = np.array(result.z2)
print(f"Densidades z2 cargadas: {len(z2_final)} barras")

# ========================================
# CARGAR MALLA PARA OBTENER GEOMETRIA
# ========================================
base_mesh_file = 'HybridMesh_Cantilever_C_lvl_1_500x100_480x80_e2_trss16x16'
hybrid_mesh_file = f'savedMeshersHybridMesher_new/{base_mesh_file}.pickle'

print(f"\nArchivo de malla: {hybrid_mesh_file}")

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
# PARAMETROS
# ========================================
beam_thickness = 100  # [mm]
beam_length = 500.0   # [mm]
beam_depth = 100.0    # [mm]

bar_diameter = 10.0   # [mm]
bar_area = np.pi * (bar_diameter / 2) ** 2  # [mm^2]
num_equivalent_bars = 2
total_steel_area = bar_area * num_equivalent_bars  # [mm^2]

max_steel_fraction = 2.0 / 100  # 2%
V_fs = 0.8
target_steel_fraction = max_steel_fraction * V_fs  # 1.6%

concrete_modulus = 22000 * ((40 + 8)/10) ** 0.3
tension_modulus = 0.01 * concrete_modulus
steel_modulus = 200 * 1000
poisson = 0.2

# Crear estructura FEM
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
# ANALISIS DE BARRAS
# ========================================
print("\n" + "=" * 100)
print("1. RESUMEN GENERAL DE LA OPTIMIZACION")
print("=" * 100)

idx_nonzero = np.where(LenBars > 0)[0]
n_real_bars = len(idx_nonzero)

print(f"\n   Total de barras en malla: {len(z2_final)}")
print(f"   Barras con longitud > 0: {n_real_bars}")
print(f"   Barras con longitud = 0: {len(z2_final) - n_real_bars}")

z2_real = z2_final[idx_nonzero]
print(f"\n   Estadisticas de densidad (barras reales, L>0):")
print(f"   - Minimo: {np.min(z2_real):.6f}")
print(f"   - Maximo: {np.max(z2_real):.6f}")
print(f"   - Promedio: {np.mean(z2_real):.6f}")
print(f"   - Desv. Est.: {np.std(z2_real):.6f}")

thresholds = [0.001, 0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
print(f"\n   Distribucion de densidades:")
for t in thresholds:
    count = np.sum(z2_real >= t)
    print(f"   - z >= {t:.3f}: {count:3d} barras ({count/n_real_bars*100:5.1f}%)")

# ========================================
# CALCULO DE VOLUMEN FINAL
# ========================================
print("\n" + "=" * 100)
print("2. CALCULO DE VOLUMEN FINAL DE ACERO")
print("=" * 100)

V_steel_final = np.sum(LenBars * z2_final) * total_steel_area
steel_fraction_final = V_steel_final / volume_concrete

print(f"\n   Formula: V_steel = Sum(L_i x z_i) x A_s")
print(f"\n   Parametros:")
print(f"   - Area de acero total: {total_steel_area:.4f} mm2")
print(f"   - Volumen de hormigon: {volume_concrete:.0f} mm3")
print(f"   - Fraccion objetivo: {target_steel_fraction*100:.2f}%")
print(f"\n   Resultados:")
print(f"   - Volumen de acero final: {V_steel_final:.4f} mm3")
print(f"   - Fraccion de acero alcanzada: {steel_fraction_final*100:.4f}%")
print(f"   - Error vs objetivo: {abs(steel_fraction_final - target_steel_fraction)*100:.4f}%")

status = "OK - Objetivo alcanzado" if abs(steel_fraction_final - target_steel_fraction) < 0.001 else "ERROR"
print(f"   - Estado: {status}")

# ========================================
# CREAR DATOS DE BARRAS
# ========================================
bar_data = []
for idx in idx_nonzero:
    L = LenBars[idx]
    z = z2_final[idx]
    n1, n2 = Bars[idx, 0], Bars[idx, 1]
    x1, y1 = Node[n1, 0], Node[n1, 1]
    x2, y2 = Node[n2, 0], Node[n2, 1]
    V = L * z * total_steel_area
    
    dx = x2 - x1
    dy = y2 - y1
    angle = np.arctan2(dy, dx) * 180 / np.pi
    
    if abs(angle) < 5 or abs(angle) > 175:
        bar_type = "Horizontal"
    elif abs(abs(angle) - 90) < 5:
        bar_type = "Vertical"
    else:
        bar_type = "Diagonal"
    
    bar_data.append({
        'idx': idx, 'n1': n1, 'n2': n2,
        'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
        'L': L, 'z': z, 'V': V,
        'angle': angle, 'type': bar_type
    })

bar_data_sorted = sorted(bar_data, key=lambda x: x['z'], reverse=True)

# ========================================
# TABLA DETALLADA
# ========================================
print("\n" + "=" * 100)
print("3. TABLA COMPLETA: BARRAS ORDENADAS POR DENSIDAD")
print("=" * 100)

header = f"{'#':>4} {'Idx':>6} {'N1':>6} {'N2':>6} {'Long(mm)':>12} {'Densidad':>12} {'Vol(mm3)':>14} {'Tipo':>12} {'Ang':>8}"
print(f"\n   {header}")
print("   " + "-" * 100)

total_V = 0
for i, bar in enumerate(bar_data_sorted):
    total_V += bar['V']
    row = f"{i+1:>4} {bar['idx']:>6} {bar['n1']:>6} {bar['n2']:>6} {bar['L']:>12.4f} {bar['z']:>12.6f} {bar['V']:>14.4f} {bar['type']:>12} {bar['angle']:>8.1f}"
    print(f"   {row}")

print("   " + "-" * 100)
sum_L = sum([b['L'] for b in bar_data_sorted])
print(f"   {'TOTAL':>4} {'':<6} {'':<6} {'':<6} {sum_L:>12.4f} {'':<12} {total_V:>14.4f}")

# ========================================
# TOP 20 MAS IMPORTANTES
# ========================================
print("\n" + "=" * 100)
print("4. TOP 20 BARRAS MAS IMPORTANTES (por densidad)")
print("=" * 100)

top_n = min(20, len(bar_data_sorted))
top_bars = bar_data_sorted[:top_n]

header2 = f"{'Rank':>6} {'Long(mm)':>12} {'Densidad':>12} {'Vol(mm3)':>15} {'Tipo':>12} {'Posicion':<30}"
print(f"\n   {header2}")
print("   " + "-" * 90)

for i, bar in enumerate(top_bars):
    pos = f"({bar['x1']:.0f},{bar['y1']:.0f})-({bar['x2']:.0f},{bar['y2']:.0f})"
    row = f"{i+1:>6} {bar['L']:>12.4f} {bar['z']:>12.6f} {bar['V']:>15.4f} {bar['type']:>12} {pos:<30}"
    print(f"   {row}")

vol_top = sum([b['V'] for b in top_bars])
print(f"\n   Volumen acumulado Top {top_n}: {vol_top:.4f} mm3 ({vol_top/V_steel_final*100:.2f}% del total)")

# ========================================
# RESUMEN POR TIPO
# ========================================
print("\n" + "=" * 100)
print("5. RESUMEN POR TIPO DE BARRA")
print("=" * 100)

bar_types = ['Horizontal', 'Vertical', 'Diagonal']
print(f"\n   {'Tipo':<12} {'Cant':>6} {'Long Total':>14} {'Vol Total':>14} {'% Vol':>8} {'z_min':>10} {'z_max':>10} {'z_prom':>10}")
print("   " + "-" * 95)

for btype in bar_types:
    bars_of_type = [b for b in bar_data if b['type'] == btype]
    if len(bars_of_type) > 0:
        total_L = sum([b['L'] for b in bars_of_type])
        total_V = sum([b['V'] for b in bars_of_type])
        avg_z = np.mean([b['z'] for b in bars_of_type])
        max_z = max([b['z'] for b in bars_of_type])
        min_z = min([b['z'] for b in bars_of_type])
        pct = total_V/V_steel_final*100
        
        print(f"   {btype:<12} {len(bars_of_type):>6} {total_L:>14.4f} {total_V:>14.4f} {pct:>7.2f}% {min_z:>10.6f} {max_z:>10.6f} {avg_z:>10.6f}")

# ========================================
# VERIFICACION DETALLADA POR BARRA
# ========================================
print("\n" + "=" * 100)
print("6. VERIFICACION DETALLADA DEL CALCULO DE VOLUMEN")
print("=" * 100)

print(f"\n   Barras con densidad >= 0.01 (activas significativas):")
print(f"\n   {'#':>4} {'L(mm)':>12} {'z':>12} {'L*z':>12} {'V=L*z*As':>15} {'% del Total':>12}")
print("   " + "-" * 75)

active_bars = [b for b in bar_data_sorted if b['z'] >= 0.01]
cumulative_V = 0
for i, bar in enumerate(active_bars):
    Lz = bar['L'] * bar['z']
    cumulative_V += bar['V']
    pct = bar['V'] / V_steel_final * 100
    print(f"   {i+1:>4} {bar['L']:>12.4f} {bar['z']:>12.6f} {Lz:>12.6f} {bar['V']:>15.4f} {pct:>11.4f}%")

print("   " + "-" * 75)
print(f"   {'TOTAL':>4} {'':<12} {'':<12} {'':<12} {cumulative_V:>15.4f} {cumulative_V/V_steel_final*100:>11.2f}%")

# ========================================
# TABLA RESUMEN FINAL
# ========================================
print("\n" + "=" * 100)
print("7. TABLA RESUMEN FINAL")
print("=" * 100)

print(f"""
   +------------------------------------------+------------------------------------------+
   |          PARAMETROS ESTRUCTURA           |             VALORES                      |
   +------------------------------------------+------------------------------------------+
   | Longitud de viga (mm)                    | {beam_length:>40.1f} |
   | Altura de viga (mm)                      | {beam_depth:>40.1f} |
   | Espesor fuera del plano (mm)             | {beam_thickness:>40.1f} |
   | Volumen de hormigon (mm3)                | {volume_concrete:>40.0f} |
   +------------------------------------------+------------------------------------------+
   |          PARAMETROS ACERO                |             VALORES                      |
   +------------------------------------------+------------------------------------------+
   | Diametro de barra (mm)                   | {bar_diameter:>40.1f} |
   | Area por barra (mm2)                     | {bar_area:>40.4f} |
   | Numero de barras equivalentes            | {num_equivalent_bars:>40d} |
   | Area total de acero (mm2)                | {total_steel_area:>40.4f} |
   +------------------------------------------+------------------------------------------+
   |          RESTRICCIONES                   |             VALORES                      |
   +------------------------------------------+------------------------------------------+
   | Fraccion maxima de acero (%)             | {max_steel_fraction*100:>40.2f} |
   | Factor de reduccion V_fs                 | {V_fs:>40.2f} |
   | Fraccion objetivo (%)                    | {target_steel_fraction*100:>40.2f} |
   +------------------------------------------+------------------------------------------+
   |          RESULTADOS                      |             VALORES                      |
   +------------------------------------------+------------------------------------------+
   | Total barras en malla                    | {len(z2_final):>40d} |
   | Barras activas (L > 0)                   | {n_real_bars:>40d} |
   | Barras con z >= 0.01                     | {len(active_bars):>40d} |
   | Volumen de acero final (mm3)             | {V_steel_final:>40.4f} |
   | Fraccion de acero alcanzada (%)          | {steel_fraction_final*100:>40.4f} |
   | Error vs objetivo (%)                    | {abs(steel_fraction_final - target_steel_fraction)*100:>40.4f} |
   +------------------------------------------+------------------------------------------+
""")

# ========================================
# EXPORTAR A CSV
# ========================================
csv_filename = 'resultsHybridTop_MMA/analisis_barras_optimizadas.csv'
with open(csv_filename, 'w', newline='', encoding='utf-8') as csvfile:
    fieldnames = ['Rank', 'Index', 'Node1', 'Node2', 'X1', 'Y1', 'X2', 'Y2', 
                  'Length_mm', 'Density_z', 'Volume_mm3', 'Type', 'Angle_deg', 'Pct_Total']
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
            'Length_mm': round(bar['L'], 6),
            'Density_z': round(bar['z'], 6),
            'Volume_mm3': round(bar['V'], 6),
            'Type': bar['type'],
            'Angle_deg': round(bar['angle'], 2),
            'Pct_Total': round(bar['V']/V_steel_final*100, 4)
        })

print(f"\n   Datos exportados a: {csv_filename}")

print("\n" + "=" * 100)
print("ANALISIS COMPLETADO")
print("=" * 100)
