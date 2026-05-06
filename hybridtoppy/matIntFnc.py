import numpy as np


eps = 1e-4

def simp(y,param):
    """
    SIMP material interpolation function.
    Args:
        y (float or np.ndarray): Design variable (density), between 0 and 1.
        param (float): Penalization parameter (controls interpolation nonlinearity).
        Returns:
            E (float or np.ndarray): Interpolated Young's modulus.
            dEdy (float or np.ndarray): Derivative of E with respect to y.
            V (float or np.ndarray): Volume fraction (equals y).
            dVdy (float or np.ndarray): Derivative of V with respect to y (always 1).
        """
    penal = param
    # Interpolated Young's modulus using SIMP
    E = eps + (1 - eps) * (y ** penal)
    # Volume fraction (density)
    V = y
    # Derivative of E with respect to y
    dEdy = (1 - eps) * penal * (y ** (penal - 1))
    # Derivative of V with respect to y (always 1)
    dVdy = np.ones(np.size(y))
    
    return E, dEdy, V, dVdy


def simp_h(y, param):
    """
    SIMP material interpolation with a smooth Heaviside projection.
    Args:
        y (float or np.ndarray): Design variable (density), between 0 and 1.
        param (list or tuple): [penal (float), beta (float)]
            penal: Penalization parameter.
            beta: Heaviside projection parameter (controls smoothness).
    Returns:
        E (float or np.ndarray): Interpolated Young's modulus.
        dEdy (float or np.ndarray): Derivative of E with respect to y.
        V (float or np.ndarray): Projected volume fraction.
        dVdy (float or np.ndarray): Derivative of V with respect to y.
    """
    penal = param[0]
    beta = param[1]
    # Smooth Heaviside projection
    h = 1 - np.exp(-beta * y) + y * np.exp(-beta)
    # Interpolated Young's modulus
    E = eps + (1 - eps) * h ** penal
    # Projected volume fraction
    V = h
    # Derivative of h with respect to y
    dhdy = beta * np.exp(-beta * y) + np.exp(-beta)
    # Derivative of E with respect to y
    dEdy = (1 - eps) * penal * (h ** (penal - 1)) * dhdy
    # Derivative of V with respect to y
    dVdy = dhdy
    return E, dEdy, V, dVdy

def ramp(y, param):
    """
    RAMP material interpolation function.
    Args:
        y (float or np.ndarray): Design variable (density), between 0 and 1.
        param (float): RAMP parameter (controls interpolation).
    Returns:
        E (float or np.ndarray): Interpolated Young's modulus.
        dEdy (float or np.ndarray): Derivative of E with respect to y.
        V (float or np.ndarray): Volume fraction (equals y).
        dVdy (float or np.ndarray): Derivative of V with respect to y (always 1).
    """
    q = param
    # Interpolated Young's modulus using RAMP
    E = eps + (1 - eps) * (y ** (1 + q * (1 - y)))
    # Volume fraction (density)
    V = y
    # Derivative of E with respect to y
    dEdy = ((1 - eps) * (q + 1)) / (q - q * y + 1) ** 2
    # Derivative of V with respect to y (always 1)
    dVdy = np.ones(np.size(y))
    return E, dEdy, V, dVdy

def ramp_h(y, param):
    """
    RAMP material interpolation with a smooth Heaviside projection.
    Args:
        y (float or np.ndarray): Design variable (density), between 0 and 1.
        param (list or tuple): [q (float), beta (float)]
            q: RAMP parameter.
            beta: Heaviside projection parameter (controls smoothness).
    Returns:
        E (float or np.ndarray): Interpolated Young's modulus.
        dEdy (float or np.ndarray): Derivative of E with respect to y.
        V (float or np.ndarray): Projected volume fraction.
        dVdy (float or np.ndarray): Derivative of V with respect to y.
    """
    q = param[0]
    beta = param[1]
    # Smooth Heaviside projection
    h = 1 - np.exp(-beta * y) + y * np.exp(-beta)
    # Interpolated Young's modulus using RAMP
    E = eps + (1 - eps) * h / (1 + q * (1 - h))
    # Projected volume fraction
    V = h
    # Derivative of h with respect to y
    dhdy = beta * np.exp(-beta * y) + np.exp(-beta)
    # Derivative of E with respect to y
    dEdy = ((1 - eps) * (q + 1)) / ((q - q * h + 1) ** 2) * dhdy
    # Derivative of V with respect to y
    dVdy = dhdy
    return E, dEdy, V, dVdy