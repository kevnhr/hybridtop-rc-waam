import numpy as np
from .distFunctions import *

class GenericDomain():
    def Dist(self,P):
        pass
    def BC(self,Node,Element):
        pass
    def PFix(self):
        pass


class MbbDomain(GenericDomain):
    def __init__(self):
        self.BdBox = np.array([0,2,0,1])

    def Dist(self, P):
        return dRectangle(P, self.BdBox[0], self.BdBox[1], self.BdBox[2], self.BdBox[3])

    def BC(self,Node,Element=None):
        eps = 0.1 * np.sqrt((self.BdBox[1] - self.BdBox[0]) * (self.BdBox[3] - self.BdBox[2]) / np.size(Node, 0))
        LeftEdgeNodes = np.nonzero(abs(Node[:, 0]-self.BdBox[0]) < eps)
        LeftUpperNode = np.nonzero(np.logical_and(abs(Node[:, 0]-self.BdBox[0]) < eps , abs(Node[:, 1]-self.BdBox[3]) < eps))
        RigthBottomNode = np.nonzero(np.logical_and(abs(Node[:, 0]-self.BdBox[1]) < eps , abs(Node[:, 1]-self.BdBox[2]) < eps))
        FixedNodes = np.append(LeftEdgeNodes,RigthBottomNode)
        Supp = np.zeros((len(FixedNodes), 3),dtype=int)
        Supp[:, 0] = FixedNodes
        Supp[0: -1, 1]=1
        Supp[-1, 2] = 1
        Load = np.append(LeftUpperNode,[0,-0.5]).reshape(1,3)
        return Supp, Load

    def PFix(self):
        return []

class CompleteBeamDomain(GenericDomain):
    def __init__(self, L=4.0, H=1.0):
        """
        Complete simply supported beam domain without symmetry
        Based on MbbDomain structure
        
        Args:
            L: Total beam length
            H: Beam height
        """
        self.BdBox = np.array([0, L, 0, H])
        self.L = L
        self.H = H

    def Dist(self, P):
        return dRectangle(P, self.BdBox[0], self.BdBox[1], self.BdBox[2], self.BdBox[3])

    def BC(self, Node, Element=None):
        eps = 0.1 * np.sqrt((self.BdBox[1] - self.BdBox[0]) * (self.BdBox[3] - self.BdBox[2]) / np.size(Node, 0))
        
        # Left support node (x=0, y=0) - pinned support
        LeftSupportNode = np.nonzero(np.logical_and(abs(Node[:, 0] - self.BdBox[0]) < eps, 
                                                   abs(Node[:, 1] - self.BdBox[2]) < eps))
        
        # Right support node (x=L, y=0) - roller support  
        RightSupportNode = np.nonzero(np.logical_and(abs(Node[:, 0] - self.BdBox[1]) < eps, 
                                                    abs(Node[:, 1] - self.BdBox[2]) < eps))
        
        # Load node at center top (x=L/2, y=H)
        CenterTopNode = np.nonzero(np.logical_and(abs(Node[:, 0] - self.L/2) < eps, 
                                                 abs(Node[:, 1] - self.BdBox[3]) < eps))
        
        # Combine support nodes
        FixedNodes = np.append(LeftSupportNode, RightSupportNode)
        
        # Create support conditions matrix
        Supp = np.zeros((len(FixedNodes), 3), dtype=int)
        Supp[:, 0] = FixedNodes
        
        # Left support: fix both x and y displacements (pinned)
        Supp[0:len(LeftSupportNode[0]), 1] = 1  # Fix x displacement
        Supp[0:len(LeftSupportNode[0]), 2] = 1  # Fix y displacement
        
        # Right support: fix only y displacement (roller)
        Supp[len(LeftSupportNode[0]):, 2] = 1   # Fix y displacement only
        
        # Load at center top
        if len(CenterTopNode[0]) > 0:
            Load = np.array([[CenterTopNode[0][0], 0, -1.0]])
        else:
            # If no exact center node found, create a dummy load
            Load = np.array([[0, 0, -1.0]])
        
        return Supp, Load

    def PFix(self):
        return []

class MichellDomain(GenericDomain):
    def __init__(self):
        self.BdBox = np.array([0,5,-2,2])
    def Dist(self,P):
        d1 = dRectangle(P, self.BdBox[0], self.BdBox[1], self.BdBox[2], self.BdBox[3])
        d2 = dCircle(P, 0, 0, self.BdBox[3] / 2)
        return dDiff(d1, d2)
    def BC(self, Node, Element =None):
        eps = 0.1 * np.sqrt((self.BdBox[1] - self.BdBox[0]) * (self.BdBox[3] - self.BdBox[2]) / np.size(Node, 0))
        CircleNodes, = np.nonzero(abs(np.sqrt(Node[:,0]**2+Node[:,1]**2)-1.0)<eps)
        Supp = np.ones((len(CircleNodes), 3))
        Supp[:, 0] = CircleNodes
        MidRightFace = np.sqrt((Node[:, 0] - self.BdBox[1])** 2 + (Node[:, 1]-(self.BdBox[2] + self.BdBox[3]) / 2)** 2)
        MidRightFace = np.argsort(MidRightFace)
        Load = np.array([[MidRightFace[0],0,-1]])
        return Supp, Load
    def PFix(self):
        return np.array([[5,0]])

class HPierDomain(GenericDomain):
    def __init__(self):
        self.BdBox = np.array([0,1/2,0,3/4])
        self.RectD1 = np.array([0,1/12,0,3/4])
        self.RectD2 = np.array([1/12 ,1/2 ,1/2 ,3/4])
        self.Line = np.array([1/12,1/2,1/2,23/36])
    def Dist(self,P):
        d1 = dRectangle(P,self.RectD1[0],self.RectD1[1],self.RectD1[2],self.RectD1[3])
        d2 = dRectangle(P,self.RectD2[0],self.RectD2[1],self.RectD2[2],self.RectD2[3])
        d3 = dLine(P,self.Line[0],self.Line[1],self.Line[2],self.Line[3])
        d4 = dDIntesect(d2,d3)
        return dUnion(d4,d1)
    def BC(self,Node,Element):
        eps = 0.1 * np.sqrt((self.BdBox[1] - self.BdBox[0]) * (self.BdBox[3] - self.BdBox[2]) / np.size(Node, 0))
        LeftEdgeNodes, = np.nonzero(abs(Node[:, 0]-self.BdBox[0]) < eps)
        BottomNodes, = np.nonzero(abs(Node[:,1]-self.BdBox[2])<eps)
        LoadNode1 = np.nonzero(np.logical_and(abs(Node[:, 0]-self.BdBox[1]) < eps , abs(Node[:, 1]-self.BdBox[3]) < eps))[0][0]
        LoadNode2 = np.nonzero(np.logical_and(abs(Node[:, 0]-(self.BdBox[1]/3)) < eps , abs(Node[:, 1]-(self.BdBox[3])) < eps))[0][0]
        FixedNodes = np.append(LeftEdgeNodes,BottomNodes)
        Supp = np.zeros((len(FixedNodes), 3), dtype=int)
        Supp[:, 0] = FixedNodes
        Supp[0: len(Supp), 1] = 1
        Supp[len(LeftEdgeNodes):len(Supp), 2] = 1
        Load = np.array([[LoadNode1,0, -0.5],
                         [LoadNode2,0,-0.5]])

        return Supp, Load
    def PFix(self):
        return np.array([[ self.BdBox[1]/3 , self.BdBox[3] ]])

class ShearWallFibDomain(GenericDomain):
    def __init__(self):
        self.BdBox = np.array([0, 8.1,0,8.1])
        self.RectD1 = [3.600,4.500,0,1.800]
        self.RectD2 = [3.600,4.500,2.700,4.5]
        self.RectD3 = [3.600,4.500,5.4,7.2]
    def Dist(self,P):
        d1 = dRectangle(P, self.BdBox[0], self.BdBox[1], self.BdBox[2], self.BdBox[3])
        d2 = dRectangle(P,self.RectD1[0], self.RectD1[1], self.RectD1[2], self.RectD1[3])
        d3 = dRectangle(P,self.RectD2[0], self.RectD2[1], self.RectD2[2], self.RectD2[3])
        d4 = dRectangle(P,self.RectD3[0], self.RectD3[1], self.RectD3[2], self.RectD3[3])
        d = dDiff(d1,d2)
        d = dDiff(d,d3)
        d = dDiff(d,d4)
        return d
    def BC(self,Node,Element):
        eps = 0.1 * np.sqrt((self.BdBox[1] - self.BdBox[0]) * (self.BdBox[3] - self.BdBox[2]) / np.size(Node, 0))
        BottomNodes, = np.nonzero(abs(Node[:, 1] - self.BdBox[2]) < eps)
        LeftNode1, = np.nonzero(np.logical_and(abs(Node[:, 0]-self.BdBox[0]) < eps , abs(Node[:, 1]-self.BdBox[3]) < eps))
        LeftNode2, = np.nonzero(np.logical_and(abs(Node[:, 0]-self.BdBox[0]) < eps , abs(Node[:, 1]-(self.BdBox[3]-2.7)) < eps))
        LeftNode3, = np.nonzero(np.logical_and(abs(Node[:, 0]-self.BdBox[0]) < eps , abs(Node[:, 1]-(self.BdBox[3]-5.4)) < eps))
        Supp = np.ones((len(BottomNodes),3))
        Supp[:,0] = BottomNodes
        Load = np.array([[LeftNode1[0],1,0],
                         [LeftNode2[0], 1, 0],
                         [LeftNode3[0], 1, 0]])
        return Supp,Load
    def PFix(self):
        return np.array([[self.BdBox[0],self.BdBox[3]],
                         [self.BdBox[0],self.BdBox[3]-2.7],
                         [self.BdBox[0], self.BdBox[3]-5.4]
                    ])

class LshapeDomain(GenericDomain):
    def __init__(self):
        self.BdBox = np.array([0.0, 1.4, 0, 0.6])
        self.Rectangle1 = np.array([0.3,0.7,0.2,0.4])
        self.Rectangle2 = np.array([1.0,1.4,0.3,0.6])
    def Dist(self,P):
        d1 = dRectangle(P,self.BdBox[0],self.BdBox[1],self.BdBox[2],self.BdBox[3])
        d2 = dRectangle(P,self.Rectangle1[0],self.Rectangle1[1],self.Rectangle1[2],self.Rectangle1[3])
        d3 = dRectangle(P,self.Rectangle2[0],self.Rectangle2[1],self.Rectangle2[2],self.Rectangle2[3])
        d = dDiff(d1,d2)
        return dDiff(d,d3)
    def BC(self,Node,Element):
        eps = 0.1 * np.sqrt((self.BdBox[1] - self.BdBox[0]) * (self.BdBox[3] - self.BdBox[2]) / np.size(Node, 0))
        FixedNode1 = np.sqrt((Node[:,0]-(self.BdBox[0]+0.100))**2+(Node[:,1]-self.BdBox[2])**2)
        FixedNode1 = np.argsort(FixedNode1)
        FixedNode2 = np.sqrt((Node[:,0]-(self.BdBox[1]-0.100))**2+(Node[:,1]-self.BdBox[2])**2)
        FixedNode2 = np.argsort(FixedNode2)
        LoadNode = np.sqrt((Node[:,0]-(self.Rectangle1[0]+self.Rectangle1[1])/2)**2+(Node[:,1]-self.BdBox[3])**2)
        LoadNode = LoadNode.argsort()
        FixedNode = np.array([FixedNode1[0],FixedNode2[0]])
        Supp = np.ones((len(FixedNode),3))
        Supp[:,0] = FixedNode
        Supp[1,1] = 0
        Load = np.array([[LoadNode[0],0,-1]])
        return Supp,Load
    def PFix(self):
        return np.array([[(self.BdBox[0]+0.100),self.BdBox[2]],
                         [(self.BdBox[1]-0.100),self.BdBox[2]],
                         [((self.Rectangle1[0]+self.Rectangle1[1])/2),self.BdBox[3]]])

class Lshape2Domain:
    def __init__(self):
        self.BdBox = np.array([0.0,2.0,0.0,1.0])
        self.Rect1 = np.array([0.0,0.4,0.0,0.4])
        self.Rect2 = np.array([1.2,1.6,0.4,0.6])
    def Dist(self,P):
        d1 = dRectangle(P, self.BdBox[0], self.BdBox[1], self.BdBox[2], self.BdBox[3])
        d2 = dRectangle(P, self.Rect1[0], self.Rect1[1], self.Rect1[2], self.Rect1[3])
        d3 = dRectangle(P, self.Rect2[0], self.Rect2[1], self.Rect2[2], self.Rect2[3])
        d = dDiff(d1, d2)
        return dDiff(d, d3)
    def BC(self,Node,Element):
        eps = 0.1 * np.sqrt((self.BdBox[1] - self.BdBox[0]) * (self.BdBox[3] - self.BdBox[2]) / np.size(Node, 0))
        FixedNode1 = np.sqrt((Node[:, 0] - (self.BdBox[0] + 0.200)) ** 2 + (Node[:, 1] - self.Rect1[3]) ** 2)
        FixedNode1=np.argsort(FixedNode1)
        FixedNode2 = np.sqrt((Node[:, 0] - (self.BdBox[1] - 0.200)) ** 2 + (Node[:, 1] - self.BdBox[2]) ** 2)
        FixedNode2=np.argsort(FixedNode2)
        LoadNode = np.sqrt(
            (Node[:, 0] - (self.BdBox[0] + self.BdBox[1]) / 2) ** 2 + (Node[:, 1] - self.BdBox[3]) ** 2)
        LoadNode = LoadNode.argsort()
        FixedNode = np.array([FixedNode1[0], FixedNode2[0]])
        Supp = np.ones((len(FixedNode), 3))
        Supp[:, 0] = FixedNode
        Supp[1, 1] = 0
        Load = np.array([[LoadNode[0], 0, -1]])
        return Supp, Load

    def PFix(self):
        return []


class Lshape3Domain:
    def __init__(self):
        self.BdBox = np.array([0,1.65,0,0.6])
        self.Rect1 = np.array([0,1.35,0,0.15])
        self.Rect2 = np.array([0.9,1.05,0.3,0.45])


    def Dist(self, P):
        d1 = dRectangle(P, self.BdBox[0], self.BdBox[1], self.BdBox[2], self.BdBox[3])
        d2 = dRectangle(P, self.Rect1[0], self.Rect1[1], self.Rect1[2], self.Rect1[3])
        d3 = dRectangle(P, self.Rect2[0], self.Rect2[1], self.Rect2[2], self.Rect2[3])
        d = dDiff(d1, d2)
        return dDiff(d, d3)

    def BC(self, Node, Element):
        eps = 0.1 * np.sqrt((self.BdBox[1] - self.BdBox[0]) * (self.BdBox[3] - self.BdBox[2]) / np.size(Node, 0))
        FixedNode1 = np.sqrt((Node[:, 0] - (self.BdBox[0] + 0.15)) ** 2 + (Node[:, 1] - self.Rect1[3]) ** 2)
        FixedNode1=np.argsort(FixedNode1)
        BottomNodes, = np.nonzero(abs(Node[:, 1] - self.BdBox[2]) < eps)
        LoadNode = np.sqrt( (Node[:, 0] - 0.6) ** 2 + (Node[:, 1] - self.BdBox[3]) ** 2)
        LoadNode = LoadNode.argsort()
        FixedNode = np.append(FixedNode1[0], BottomNodes)
        Supp = np.ones((len(FixedNode), 3))
        Supp[:, 0] = FixedNode
        Supp[0, 1] = 0
        Load = np.array([[LoadNode[0], 0, -1]])
        return Supp, Load

    def PFix(self):
        return []


class SimplySuportedBeamDomain(GenericDomain):
    def __init__(self, Lx=2.0, Ly=0.5):
        # Usar simetría para modelar solo la mitad de la viga
        # Viga simplemente apoyada: L total = 2*Lx, altura = Ly
        # Modelamos la mitad derecha desde el centro (x=0) hasta el apoyo derecho (x=Lx)
        self.BdBox = np.array([0, Lx, 0, Ly])
    
    def Dist(self, P):
        return dRectangle(P, self.BdBox[0], self.BdBox[1], self.BdBox[2], self.BdBox[3])
    
    def BC(self, Node, Element=None):
        eps = 0.1 * np.sqrt((self.BdBox[1] - self.BdBox[0]) * (self.BdBox[3] - self.BdBox[2]) / np.size(Node, 0))
        
        # Apoyo simple en el extremo derecho (x = Lx, y = 0)
        # Restringir solo desplazamiento vertical (uy = 0)
        RightSupportNode, = np.nonzero(np.logical_and(
            abs(Node[:, 0] - self.BdBox[1]) < eps, 
            abs(Node[:, 1] - self.BdBox[2]) < eps))
        
        # Condición de simetría en el borde izquierdo (x = 0, centro de la viga)
        # Restringir desplazamiento horizontal (ux = 0)
        LeftEdgeNodes, = np.nonzero(abs(Node[:, 0] - self.BdBox[0]) < eps)
        
        # Nodo de carga puntual en el centro superior (x = 0, y = Ly)
        # Por simetría, la carga total se aplica en el centro de la viga completa
        LoadNode, = np.nonzero(np.logical_and(
            abs(Node[:, 0] - self.BdBox[0]) < eps, 
            abs(Node[:, 1] - self.BdBox[3]) < eps))
        
        # Configurar restricciones de soportes
        # Apoyo simple: solo una restricción de desplazamiento vertical
        Supp_support = np.zeros((len(RightSupportNode), 3), dtype=int)
        Supp_support[:, 0] = RightSupportNode
        Supp_support[:, 2] = 1  # Restricción en Y (vertical)
        
        # Condición de simetría: restricción de desplazamiento horizontal
        Supp_symmetry = np.zeros((len(LeftEdgeNodes), 3), dtype=int)
        Supp_symmetry[:, 0] = LeftEdgeNodes
        Supp_symmetry[:, 1] = 1  # Restricción en X (horizontal)
        
        # Combinar todas las restricciones
        if len(Supp_support) > 0 and len(Supp_symmetry) > 0:
            Supp = np.vstack([Supp_symmetry, Supp_support])
        elif len(Supp_support) > 0:
            Supp = Supp_support
        elif len(Supp_symmetry) > 0:
            Supp = Supp_symmetry
        else:
            Supp = np.zeros((0, 3), dtype=int)
        
        # Carga puntual en el centro (mitad de la carga total por simetría)
        if len(LoadNode) > 0:
            Load = np.array([[LoadNode[0], 0, -1.0]])  # Carga hacia abajo
        else:
            Load = np.zeros((0, 3))
        
        return Supp, Load
    
    def PFix(self):
        # Punto fijo en el apoyo derecho para evitar movimiento de cuerpo rígido
        return np.array([[self.BdBox[1], self.BdBox[2]]])


class FullSimplySuportedBeamDomain(GenericDomain):
    def __init__(self, L=4.0, H=0.5):
        """
        Dominio para viga simplemente apoyada completa (sin simetría)
        
        Args:
            L: Longitud total de la viga
            H: Altura de la viga
        """
        # Viga completa: 0 ≤ x ≤ L, 0 ≤ y ≤ H
        self.BdBox = np.array([0, L, 0, H])
        self.L = L  # Longitud total
        self.H = H  # Altura
    
    def Dist(self, P):
        return dRectangle(P, self.BdBox[0], self.BdBox[1], self.BdBox[2], self.BdBox[3])
    
    def BC(self, Node, Element=None):
        eps = 0.1 * np.sqrt((self.BdBox[1] - self.BdBox[0]) * (self.BdBox[3] - self.BdBox[2]) / np.size(Node, 0))
        
        # Apoyo simple izquierdo (x = 0, y = 0)
        # Restringir desplazamientos vertical y horizontal
        LeftSupportNode, = np.nonzero(np.logical_and(
            abs(Node[:, 0] - self.BdBox[0]) < eps, 
            abs(Node[:, 1] - self.BdBox[2]) < eps))
        
        # Apoyo simple derecho (x = L, y = 0)
        # Restringir solo desplazamiento vertical
        RightSupportNode, = np.nonzero(np.logical_and(
            abs(Node[:, 0] - self.BdBox[1]) < eps, 
            abs(Node[:, 1] - self.BdBox[2]) < eps))
        
        # Nodo de carga puntual en el centro superior (x = L/2, y = H)
        LoadNode, = np.nonzero(np.logical_and(
            abs(Node[:, 0] - self.L/2) < eps, 
            abs(Node[:, 1] - self.BdBox[3]) < eps))
        
        # Configurar restricciones de soportes
        Supp_list = []
        
        # Apoyo izquierdo: restricción completa (ux=0, uy=0)
        if len(LeftSupportNode) > 0:
            Supp_left = np.zeros((len(LeftSupportNode), 3), dtype=int)
            Supp_left[:, 0] = LeftSupportNode
            Supp_left[:, 1] = 1  # Restricción en X
            Supp_left[:, 2] = 1  # Restricción en Y
            Supp_list.append(Supp_left)
        
        # Apoyo derecho: solo restricción vertical (uy=0)
        if len(RightSupportNode) > 0:
            Supp_right = np.zeros((len(RightSupportNode), 3), dtype=int)
            Supp_right[:, 0] = RightSupportNode
            Supp_right[:, 2] = 1  # Solo restricción en Y
            Supp_list.append(Supp_right)
        
        # Combinar todas las restricciones
        if len(Supp_list) > 0:
            Supp = np.vstack(Supp_list)
        else:
            Supp = np.zeros((0, 3), dtype=int)
        
        # Carga puntual en el centro superior
        if len(LoadNode) > 0:
            Load = np.array([[LoadNode[0], 0, -1.0]])  # Carga hacia abajo
        else:
            Load = np.zeros((0, 3))
        
        return Supp, Load
    
    def PFix(self):
        # Punto fijo en el apoyo izquierdo
        return np.array([[self.BdBox[0], self.BdBox[2]]])


class TwoPointLoadBeamDomain(GenericDomain):
    def __init__(self, L=4.0, H=0.5, load_pos_frac=0.3):
        """
        Dominio para viga simplemente apoyada con dos cargas puntuales simétricas
        
        Args:
            L: Longitud total de la viga
            H: Altura de la viga
            load_pos_frac: Fracción de la longitud desde cada extremo donde se aplican las cargas (0 < load_pos_frac < 0.5)
        """
        # Viga completa: 0 ≤ x ≤ L, 0 ≤ y ≤ H
        self.BdBox = np.array([0, L, 0, H])
        self.L = L  # Longitud total
        self.H = H  # Altura
        self.load_pos_frac = load_pos_frac  # Posición de las cargas como fracción de L
        
        # Posiciones de las cargas simétricas
        self.x1 = L * load_pos_frac         # Primera carga desde el extremo izquierdo
        self.x2 = L * (1 - load_pos_frac)   # Segunda carga desde el extremo derecho (simétrica)
    
    def Dist(self, P):
        return dRectangle(P, self.BdBox[0], self.BdBox[1], self.BdBox[2], self.BdBox[3])
    
    def BC(self, Node, Element=None):
        eps = 0.1 * np.sqrt((self.BdBox[1] - self.BdBox[0]) * (self.BdBox[3] - self.BdBox[2]) / np.size(Node, 0))
        
        # Apoyo simple izquierdo (x = 0, y = 0)
        # Restringir desplazamientos vertical y horizontal (apoyo fijo)
        LeftSupportNode, = np.nonzero(np.logical_and(
            abs(Node[:, 0] - self.BdBox[0]) < eps, 
            abs(Node[:, 1] - self.BdBox[2]) < eps))
        
        # Apoyo simple derecho (x = L, y = 0)
        # Restringir solo desplazamiento vertical (apoyo deslizante)
        RightSupportNode, = np.nonzero(np.logical_and(
            abs(Node[:, 0] - self.BdBox[1]) < eps, 
            abs(Node[:, 1] - self.BdBox[2]) < eps))
        
        # Primera carga puntual en la parte superior (x = x1, y = H)
        LoadNode1, = np.nonzero(np.logical_and(
            abs(Node[:, 0] - self.x1) < eps, 
            abs(Node[:, 1] - self.BdBox[3]) < eps))
        
        # Segunda carga puntual en la parte superior (x = x2, y = H) - simétrica
        LoadNode2, = np.nonzero(np.logical_and(
            abs(Node[:, 0] - self.x2) < eps, 
            abs(Node[:, 1] - self.BdBox[3]) < eps))
        
        # Configurar restricciones de soportes
        Supp_list = []
        
        # Apoyo izquierdo: restricción completa (ux=0, uy=0)
        if len(LeftSupportNode) > 0:
            Supp_left = np.zeros((len(LeftSupportNode), 3), dtype=int)
            Supp_left[:, 0] = LeftSupportNode
            Supp_left[:, 1] = 1  # Restricción en X
            Supp_left[:, 2] = 1  # Restricción en Y
            Supp_list.append(Supp_left)
        
        # Apoyo derecho: solo restricción vertical (uy=0)
        if len(RightSupportNode) > 0:
            Supp_right = np.zeros((len(RightSupportNode), 3), dtype=int)
            Supp_right[:, 0] = RightSupportNode
            Supp_right[:, 2] = 1  # Solo restricción en Y
            Supp_list.append(Supp_right)
        
        # Combinar todas las restricciones
        if len(Supp_list) > 0:
            Supp = np.vstack(Supp_list)
        else:
            Supp = np.zeros((0, 3), dtype=int)
        
        # Cargas puntuales simétricas en la parte superior
        Load_list = []
        if len(LoadNode1) > 0:
            Load_list.append([LoadNode1[0], 0, -1.0])  # Primera carga hacia abajo
        if len(LoadNode2) > 0:
            Load_list.append([LoadNode2[0], 0, -1.0])  # Segunda carga hacia abajo
        
        if len(Load_list) > 0:
            Load = np.array(Load_list)
        else:
            Load = np.zeros((0, 3))
        
        return Supp, Load
    
    def PFix(self):
        # Punto fijo en el apoyo izquierdo para evitar movimiento de cuerpo rígido
        return np.array([[self.BdBox[0], self.BdBox[2]]])