import numpy as np
import matplotlib.pyplot as plt

from polymesherpy.polymesherpy import PolyMesher,PolyMshr_PlotMsh
from polymesherpy.domains import MbbDomain
from grandpy.printBars import printBars
from hybridtoppy.finiteElement import FiniteElementStructure
from hybridtoppy.hybridtoppy import HybridTop
from hybridtoppy.polyFilter import PolyFilter
from hybridtoppy import matIntFnc,matIntFncBar
#usando pickle para acelerar
import pickle
from grandpy.printBars import printBars
import winsound

# Fix for pickle loading: create compatibility import
import sys
import hybridmesherpy.hybridmesher as polytrussmesher
# Add the complete module path mapping
polytrussmesher.polytrussmesher = polytrussmesher
sys.modules['polytrussmesher'] = polytrussmesher
sys.modules['polytrussmesher.polytrussmesher'] = polytrussmesher


FileName = 'CompleteBeam_90x30_concrete_Steel_prueba'
pickle_in = open('savedMeshersHybridMesher_new/CompleteBeam_90x30_mesh.pickle', 'rb')
print(pickle_in)
vol = 0.90
malha = pickle.load(pickle_in)
pickle_in.close()


# Convert Element to numpy array if needed
if isinstance(malha.Element, list):
    print("Converting Element from list to numpy array...")
    # The Element list contains polygonal elements of different sizes
    # We need to determine the maximum size and pad if necessary
    max_nodes = max(len(elem) for elem in malha.Element)
    print(f"Maximum nodes per element: {max_nodes}")
    
    # Convert to object array to handle variable length elements
    element_array = np.empty(len(malha.Element), dtype=object)
    for i, elem in enumerate(malha.Element):
        element_array[i] = np.array(elem)
    malha.Element = element_array
    print("Element conversion completed")

'''printBars(malha[4], malha[0])
plt.show()'''

fem = FiniteElementStructure(malha)
P = PolyFilter(fem)
m = matIntFnc.simp
m2 = matIntFncBar.simp

opt = HybridTop(vol,P,m,m2)
opt.set_fem(fem)

penal = opt.penal
while penal <= 4:
    print(f'penal : {penal}')
    opt.penal = penal
    opt.Opt()
    penal = penal + 0.5
opt.polyPlot(tol=0.0001)


#Save Result
Result = opt.save_result()
File = open(f'resultsHybridTop_only_bars/{FileName}.pickle','wb')
pickle.dump(Result,File)
File.close()
#FiguresSave
#SVG
Svgfil = open(f'resultsHybridTop_only_bars/{FileName}.svg','wb')
plt.savefig(Svgfil,format='svg', bbox_inches='tight', dpi=300)  # Added bbox_inches='tight' for better layout
Svgfil.close()

#png
PngFil = open(f'resultsHybridTop_only_bars/{FileName}.png','wb')
plt.savefig(PngFil,format='png', bbox_inches='tight', dpi=300)
PngFil.close()

winsound.Beep(1000,1000)
plt.show()



# Debug: Check what malha contains
# print("Type of malha:", type(malha))
# print("Malha attributes:", dir(malha))
# if hasattr(malha, 'get'):
#     data = malha.get()
#     print("Data from malha.get():", len(data), "elements")
#     for i, item in enumerate(data):
#         print(f"Item {i}: type={type(item)}, shape={getattr(item, 'shape', 'no shape')}")
#         if hasattr(item, 'dtype'):
#             print(f"  dtype: {item.dtype}")
#     for i, item in enumerate(data):
#         print(f"Item {i}: type={type(item)}, shape={getattr(item, 'shape', 'no shape')}")
#         if hasattr(item, 'dtype'):
#             print(f"  dtype: {item.dtype}")

# # Fix the Element data structure issue
# print("Examining Element structure...")
# print(f"Element type: {type(malha.Element)}")
# print(f"Element length: {len(malha.Element)}")
# print(f"First few elements: {malha.Element[:3]}")



