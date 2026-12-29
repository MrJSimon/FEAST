##############################################################################
##
## Author:
##
## Description: 
##
##############################################################################

## Import packages
import numpy as np

def hyperelastic_stress_from_invariants_altair(params, F, rho = 1.0):
    """
    Description: Computes the Gauchy stress using the modified
                 invariants through a isochoric and volumetric
                 split.
      
    Input
    -------
    F :  3x3 numpy array, deformation gradient
    
    rho : float, density
    
    Returns
    -------
    sigma : 3x3 numpy array, gauchy stress
    
    W: float, strain energy potential
    
    c: float, wave-speed inside the material
    """
    
    # Initiate parameters
    C_10, C_01, C_20, C_02, C_11, C_30, C_03, C_12, C_21, D_1, D_2, D_3 = params
    
    #print(params)
    
    # Initiate identity matrix 
    I = np.eye(3)
    
    # Compute the determinant of the deformation gradient F
    J = np.linalg.det(F)
    
    # Check the deformation gradient F
    if J <= 0.0:
        raise ValueError(f"Invalid J = {J}")
        
    # Compute the left gauchy strain displacement matrix 
    B = F @ F.T
    
    # Compute the squared matrix
    B2 = B @ B
    
    # Compute invariants
    # Compute the first and second modified invariants
    I1bar = J**(-2.0/3.0)*np.trace(B)
    I2bar = J**(-4.0/3.0)*(0.5 * (np.trace(B)**2 - np.trace(B2)))
    
    # Compute partial derivatives w. respect to the modified invariants
    dWdI1b = C_10 + 2.0 * C_20 * (I1bar - 3.0) + 3.0 * C_30 * (I1bar - 3.0)**2 + C_11 * (I2bar - 3.0) + C_12 * (I2bar - 3.0)**2 + 2.0 * C_21 * (I1bar - 3.0) * (I2bar - 3.0)
    dWdI2b = C_01 + 2.0 * C_02 * (I2bar - 3.0) + 3.0 * C_03 * (I2bar - 3.0)**2 + C_11 * (I1bar - 3.0) + C_21 * (I1bar - 3.0)**2 + 2.0 * C_12 * (I1bar - 3.0) * (I2bar - 3.0)
    
    # Check compressibility terms to investigate division by zero
    if D_1 != 0.0:
        dWdJ_1 = (2.0 / D_1) * (J - 1.0)
        WJ_1 = (1.0 / D_1) * (J - 1.0)**2
        K1 = 2.0 * J * (1.0 / D_1)
    else:
        dWdJ_1 = 0.0
        WJ_1 = 0.0
        K1 = 0.0
    if D_2 != 0.0:
        dWdJ_2 = (4.0 / D_2) * (J - 1.0)**3
        WJ_2 = (1.0 / D_2) * (J - 1.0)**4
        K2 = (6.0 / D_2) * (J - 1.0)**2
    else:
        dWdJ_2 = 0.0
        WJ_2 = 0.0
        K2 = 0.0
    if D_3 != 0.0:
        dWdJ_3 = (6.0 / D_3) * (J - 1.0)**5
        WJ_3 = (1.0 / D_3) * (J - 1.0)**6
        K3 = (15.0 / D_3) * (J - 1.0)**4
    else:
        dWdJ_3 = 0.0
        WJ_3 = 0.0
        K3 = 0.0
    
    # Compute total compressibility term
    dWdJ = dWdJ_1 + dWdJ_2 + dWdJ_3
    
    # Compute substitution parameters
    alpha = (2.0/J) * (dWdI1b + I1bar * dWdI2b) * J**(-2.0/3.0)
    beta  = (2.0/J) *  dWdI2b * J**(-4.0/3.0)
    gamma = (2.0/(3.0 * J)) * (I1bar * dWdI1b + 2.0 * I2bar * dWdI2b)
    
    # Compute isochoric split/part
    sigma_iso = alpha * B - beta * B2 

    # Compute volumetric split/part
    sigma_vol = (dWdJ - gamma) * I 
    
    # Compute full stress contribution
    sigma = sigma_iso + sigma_vol
    
    # Compute strain-energy density
    W1 = C_10 * (I1bar - 3.0) + C_01 * (I2bar - 3.0)
    W2 = C_20 * (I1bar - 3.0)**2 + C_02 * (I2bar - 3.0)**2 + C_11 * (I1bar - 3.0) * (I2bar - 3.0)
    W3 = C_30 * (I1bar - 3.0)**3 + C_03 * (I2bar - 3.0)**3 + C_12 * (I1bar - 3.0) * (I2bar - 3.0)**2 + C_21 * (I1bar - 3.0)**2 * (I2bar - 3.0)
    W4 = WJ_1 + WJ_2 + WJ_3
    
    W = W1 + W2 + W3 + W4
      
    # Compute tangent estimate
    K = K1 + K2 + K3
    G = 2.0 * (dWdI1b + I1bar * dWdI2b) 
    
    # Compute volume-change in density
    rho_cur = rho / J
    
    # Compute wave-speed through the material
    c_wave = np.sqrt((K + G*(4.0/3.0)) / rho_cur)
    #print(K,G)
    #print(c_wave)
    
    return sigma, W, c_wave
    
def u_mat_model_genpoly_plane_strain(params, state_vars, F, R, U,
                                        dt, total_time, step_inc,
                                        temp, d_temp, rho=1.0):
                                            
    """
    Description: Computes the generalized polynomial,
                 strain energy potential, and
                 wave-speed inside the material
                 for a 2D plane-strain model.
                 
    Input
    -------
    params: list, material-law dependent input
                  parameters
    
    F :  2x2 numpy array, deformation gradient
    
    rho : float, density
    
    Returns
    -------
    sigma : 3x3 numpy array, Gauchy stress
    
    energy_density : float, strain energy
    
    c : float, speed of sound through the material
    """
    
    # Initiate deformation gradient in 3D
    F_3D = np.zeros((3,3))
    
    # Empose the 2D deformation gradient F onto 3
    F_3D[:2, :2] = F
    
    # Set the third component to 3 (equivalent to 1 for plane-strain)
    F_3D[2, 2] = 1.0

    # Compute the Gauchy stress, energy density and wave-speed
    sigma_3D, energy_density, c = hyperelastic_stress_from_invariants_altair(params, F_3D, rho=rho)

    # Empose the 3D stresses back onto the 2D model-form 
    sig_mat = sigma_3D[:2, :2]
    
    # Compute large strain Green-lagrangian approximation
    eps_mat = 0.5 * (F.T @ F - np.eye(2))

    return sig_mat, eps_mat, state_vars, energy_density, c                                        