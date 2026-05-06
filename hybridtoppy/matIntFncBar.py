import numpy as np

def simp_linear(y, p=1, m=None):
    """
    Linear SIMP interpolation for steel bars.
    E = y, V = y
    """
    E = y      # Modulus proportional to density
    V = y      # Volume proportional to density
    dEdy = np.ones(np.size(y))
    dVdy = np.ones(np.size(y))
    return E, dEdy, V, dVdy


def simp_penalized(y, p=3, m=None):
    """
    Penalized SIMP for steel bars.
    E = y^P, V = y
    dEdy = P*y^(P-1), dVdy = 1
    Args:
        y: density (array or scalar)
        p: penalization (scalar)
    Returns:
        E: penalized elastic modulus
        dEdy: derivative of E with respect to y
        V: volume
        dVdy: derivative of V with respect to y
    """
    eps = 1e-4
    E = eps + (1 - eps) * (y ** p)
    dEdy = (1 - eps) * p * (y ** (p - 1))
    V = y
    dVdy = np.ones(np.size(y))
    return E, dEdy, V, dVdy


def modified_vts_penalization(y, p=1, m=0.2, c=100):
    """
    Implements the modified stiffness penalization function 
    from Equation (51).
    
    Parameters:
    -----------
    y : float or array
        Material density (0 to 1)
    m : float
        Threshold constant
    c : float
        Steepness constant
    
    Returns:
    --------
    E : float or array
        Penalized stiffness
    dEdy : float or array
        Derivative of E with respect to y
    V : float or array
        Volume (equals y)
    dVdy : float or array
        Derivative of V with respect to y
    """
    eps = 1e-6  # Small value to avoid singular stiffness matrix
    
    # E = eps + y / (1 + exp((-y + m) * c))
    # Prevent overflow in exponential
    exp_term = np.exp(np.clip((-y + m) * c, -100, 100))
    denominator = 1.0 + exp_term
    
    E = eps + y / denominator
    
    # Derivative: dE/dy using quotient rule
    # d/dy[y/(1+exp((-y+m)*c))] = [denominator - y*(-c)*exp_term] / denominator^2
    # Simplify: = [1 + exp_term + y*c*exp_term] / denominator^2
    numerator = denominator + y * c * exp_term
    dEdy = numerator / (denominator ** 2)
    
    V = y
    dVdy = np.ones(np.size(y))
        
    return E, dEdy, V, dVdy