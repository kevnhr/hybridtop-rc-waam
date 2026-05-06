import numpy as np
from scipy.sparse import identity
from scipy.sparse import csc_matrix
from scipy.sparse import diags

def PolyFilter(fem, R=None, mult=4):
    """
    Sensitivity filter for polygonal elements.
    
    Args:
        fem: FiniteElementStructure instance
        R: Filter radius. If None, it's calculated based on mean element area.
        mult: Multiplier for automatic radius calculation.
    """
    if R == None:
        # Calculate radius based on average element area
        mArea = sum(abs(fem.ElemArea)) / fem.NElem
        R = ((mArea / (np.pi)) ** 0.5) * mult
    elif R < 0:  # P is set to identity when R < 0 (filtering disabled)
        P = identity(fem.NElem)
        return P
        
    ElemCtrd = np.zeros((fem.NElem, 2))
    # Compute the centroids of all elements
    for el in range(0, fem.NElem):
        vx = fem.Node[fem.BiDimensionalElements[el].eNode, 0]
        vy = fem.Node[fem.BiDimensionalElements[el].eNode, 1]
        
        # Polygon centroid calculation using vertices
        temp = vx * np.append(vy[1:len(vy)], vy[0]) - vy * np.append(vx[1:len(vy)], vx[0])
        A = 0.5 * sum(temp)
        ElemCtrd[el, 0] = 1 / (6 * A) * sum((vx + np.append(vx[1:len(vy)], vx[0])) * temp)
        ElemCtrd[el, 1] = 1 / (6 * A) * sum((vy + np.append(vy[1:len(vy)], vy[0])) * temp)
        
    # Obtain distance values & indices for filtering
    d = DistPntSets(ElemCtrd, ElemCtrd, R)
    
    # Assemble the filtering matrix
    # Note: DistPntSets only saves distance values smaller than R, 
    # respecting the ball function condition for filtering.
    P = csc_matrix((1 - d[:, 2] / R, (d[:, 0].astype(int), d[:, 1].astype(int))))
    
    # Apply normalization (correction coefficient cp) to ensure partition of unity
    P = diags(1 / np.array(np.sum(P, 1)).flatten(), 0, shape=(fem.NElem, fem.NElem)) @ P
    return P

#------------------------------------- COMPUTE DISTANCE BETWEEN TWO POINT SETS ------------------------------------------
def DistPntSets(PS1, PS2, R):
    """
    Compute Euclidean distances between two sets of points within a radius R.
    """
    d = np.empty([0, 3])
    for el in range(0, np.size(PS1, 0)):
        # Calculate distances from point PS1[el] to all points in PS2
        dist = np.sqrt((PS1[el, 0] - PS2[:, 0]) ** 2 + (PS1[el, 1] - PS2[:, 1]) ** 2)
        # Find indices within filter radius
        I, = np.nonzero(dist <= R)
        J = np.zeros(np.size(I), dtype=int)
        # Store as [target_idx, source_idx, distance]
        temp = np.stack([I, J + el, dist[I]]).T
        d = np.append(d, temp, axis=0)
    return d
