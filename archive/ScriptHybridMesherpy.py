import pickle

from hybridmesherpy.hybridmesher import HybridMesher


from grandpy.printBars import printBars
import matplotlib.pyplot as plt

from grandpy.restrictionDomains import *
# FileName = 'Mbb_fpoly_epoly'
FileName = 'CompleteBeam_90x30_mesh'  # Usar la malla poligonal que acabamos de generar

#Thin mesh (malla fina)
# pickle_in = open('savedMeshersPolyMesher/Mbb/Mbb3000.pickle','rb')
pickle_in = open('savedMeshersSimplySupported\CompleteBeam_90x30.pickle','rb')

malha1 = pickle.load(pickle_in)
pickle_in.close()

#Sparse mesh (malla gruesa - usamos la misma por ahora)
# pickle_in = open('savedMeshersPolyMesher/Mbb/Mbb32.pickle','rb')
pickle_in = open(f'savedMeshersSimplySupported\CompleteBeam_60x20.pickle','rb')

malha2 = pickle.load(pickle_in)
pickle_in.close()

if len(malha1.Element)<len(malha2.Element):
    raise('Erro : mesh 1 sparser than mesh 2')


malha = HybridMesher(malha1,malha2,6)


pickle_out = open(f'savedMeshersHybridMesher_new/{FileName}.pickle','wb')
pickle.dump(malha,pickle_out)
pickle_out.close()

printBars(malha.Bars,malha.Node)

#FiguresSave
#SVG
Svgfil = open(f'savedMeshersHybridMesher_new/{FileName}.svg','wb')
plt.savefig(Svgfil,format='svg')
Svgfil.close()

#png
PngFil = open(f'savedMeshersHybridMesher_new/{FileName}.png','wb')
plt.savefig(PngFil,format='png')
PngFil.close()

plt.show()


