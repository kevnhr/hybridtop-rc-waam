import pickle
import numpy as np
from polymesherpy.polymesherpy import PolyMesher
from polymesherpy.polymesherpy import PolyMshr_PlotMsh
from polymesherpy.domains import *
import matplotlib.pyplot as plt

from polymesherpy.domains import CompleteBeamDomain


def Regular(domain, Nx, Ny, Lx, Ly):
    """
    Genera una distribución regular de puntos semilla para el mallado
    """
    # Usar márgenes más conservadores para evitar puntos muy cerca de los bordes
    margin_x = Lx / (Nx * 3)  # Margen más grande
    margin_y = Ly / (Ny * 3)  # Margen más grande

    # Generar puntos con márgenes apropiados
    x_coords = np.linspace(margin_x, Lx - margin_x, Nx)
    y_coords = np.linspace(margin_y, Ly - margin_y, Ny)
    x, y = np.meshgrid(x_coords, y_coords)
    P = np.column_stack((x.flatten(), y.flatten()))
    
    # Verificar que los puntos están dentro del dominio
    d = domain.Dist(P)
    if d.ndim > 1:
        d = d[:, -1]
    
    # Filtrar puntos que están dentro del dominio
    P_valid = P[d < -1e-6]  # Usar tolerancia más estricta
    
    print(f"Puntos generados: {len(P)}, Puntos válidos: {len(P_valid)}")
    
    # Si no hay suficientes puntos válidos, usar distribución alternativa
    if len(P_valid) < 4:
        print("Pocos puntos válidos, usando distribución alternativa...")
        # Crear una grilla más densa en el interior
        x_coords = np.linspace(Lx * 0.1, Lx * 0.9, max(4, Nx-1))
        y_coords = np.linspace(Ly * 0.1, Ly * 0.9, max(2, Ny))
        x, y = np.meshgrid(x_coords, y_coords)
        P_alt = np.column_stack((x.flatten(), y.flatten()))
        d_alt = domain.Dist(P_alt)
        if d_alt.ndim > 1:
            d_alt = d_alt[:, -1]
        P_valid = P_alt[d_alt < -1e-6]
    
    return P_valid

# Configuración del problema
# FileName = 'Complete_SuportedBeam_120x40'
FileName = 'Two_PointLoad_CompleteBeam_300x100'

# Parámetros de la malla
Nx = 30  # Número de elementos en dirección x
Ny = 10  # Número de elementos en dirección y
L = 300  # Longitud total de la viga (completa)
H = 100   # Altura de la viga

# Crear dominio con las dimensiones especificadas (viga completa)
# domain = FullSimplySuportedBeamDomain(L, H)
# domain = CompleteBeamDomain(L, H)
# domain = CompleteBeamDomain(L, H)
domain = TwoPointLoadBeamDomain(L, H, load_pos_frac=1/3)



# Generar puntos semilla regulares
P = Regular(domain, Nx, Ny, L, H)

print("Generando malla poligonal para viga completa simplemente apoyada...")
print(f"Dominio: {L} x {H} (viga completa)")
print(f"Elementos: {Nx} x {Ny}")
print(f"Puntos semilla válidos: {len(P)}")

malha = PolyMesher(domain, 1000, 1, P)

# Obtener condiciones de contorno para análisis
Supp, Load = domain.BC(malha.Node)

print(f"\n=== CONDICIONES DE CONTORNO (VIGA COMPLETA) ===")
print(f"Número de nodos restringidos: {len(Supp)}")
print(f"Número de cargas aplicadas: {len(Load)}")

# Analizar restricciones
supp_left = Supp[(Supp[:, 1] == 1) & (Supp[:, 2] == 1)]  # Apoyo izquierdo (ambas restricciones)
supp_right = Supp[(Supp[:, 1] == 0) & (Supp[:, 2] == 1)]  # Apoyo derecho (solo Y)

print(f"Apoyo izquierdo (ux=0, uy=0): {len(supp_left)} nodos")
print(f"Apoyo derecho (uy=0): {len(supp_right)} nodos")

# Verificar ubicaciones de las restricciones
if len(supp_left) > 0:
    nodes_left = malha.Node[supp_left[:, 0].astype(int)]
    print(f"Apoyo izquierdo - X promedio: {np.mean(nodes_left[:, 0]):.3f} (debería estar cerca de 0)")

if len(supp_right) > 0:
    nodes_right = malha.Node[supp_right[:, 0].astype(int)]
    print(f"Apoyo derecho - X promedio: {np.mean(nodes_right[:, 0]):.3f} (debería estar cerca de {L})")

# Verificar carga
if len(Load) > 0:
    load_node = malha.Node[Load[0, 0].astype(int)]
    print(f"Nodo de carga - Posición: ({load_node[0]:.3f}, {load_node[1]:.3f})")
    print(f"Carga aplicada: Fx={Load[0, 1]}, Fy={Load[0, 2]}")
    print(f"Centro esperado: ({L/2}, {H})")

# Guardar resultados
print("\nSaving results...")


# Guardar objeto PolyMesher
pickle_out = open(f'savedMeshersSimplySupported/{FileName}.pickle', 'wb')
pickle.dump(malha, pickle_out)
pickle_out.close()

# Visualizar con condiciones de contorno

# Subplot 2: Malla con condiciones de contorno

PolyMshr_PlotMsh(malha.Node, malha.Element, domain)

# Marcar apoyo izquierdo (restricciones completas) - azul
if len(supp_left) > 0:
    nodes_left = malha.Node[supp_left[:, 0].astype(int)]
    plt.scatter(nodes_left[:, 0], nodes_left[:, 1], c='blue', s=80, 
               marker='s', label='Apoyo fijo (ux=0, uy=0)', zorder=5)

# Marcar apoyo derecho (solo restricción vertical) - rojo
if len(supp_right) > 0:
    nodes_right = malha.Node[supp_right[:, 0].astype(int)]
    plt.scatter(nodes_right[:, 0], nodes_right[:, 1], c='red', s=80, 
               marker='^', label='Apoyo simple (uy=0)', zorder=5)

# Marcar carga - verde
if len(Load) > 0:
    # Plot all the loads available
    for load in Load:
        load_node = malha.Node[load[0].astype(int)]
        plt.scatter(load_node[0], load_node[1], c='green', s=100, 
                   marker='v', label='Carga aplicada', zorder=5)
        plt.arrow(load_node[0], load_node[1]+2, load[1]*0.1, load[2]*0.1,
                    head_width=1.5, head_length=3, fc='green', ec='green', zorder=6)
# Evitar etiquetas duplicadas en la leyenda
handles, labels = plt.gca().get_legend_handles_labels()
by_label = dict(zip(labels, handles))
plt.legend(by_label.values(), by_label.keys())

plt.title('Condiciones de Contorno - Viga Completa')
plt.xlabel('X')
plt.ylabel('Y')
plt.legend()
plt.grid(True, alpha=0.3)
plt.axis('equal')

plt.tight_layout()

# Guardar figuras
Svgfil = open(f'savedMeshersSimplySupported/{FileName}.svg', 'wb')
plt.savefig(Svgfil, format='svg', bbox_inches='tight', dpi=300)
Svgfil.close()

PngFil = open(f'savedMeshersSimplySupported/{FileName}.png', 'wb')
plt.savefig(PngFil, format='png', bbox_inches='tight', dpi=300)
PngFil.close()

plt.show()

print(f"\nArchivos guardados en:")
print(f"  - savedMeshersSimplySupported/{FileName}.pickle")
print(f"  - savedMeshersSimplySupported/{FileName}.svg")
print(f"  - savedMeshersSimplySupported/{FileName}.png")
