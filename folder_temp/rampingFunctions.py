##############################################################################
##
## Author:      
##
## Description: The script contains available ramping function to ease
##              explicit analysis
##
##############################################################################


# Load in modulus
#import numpy as np

def logistic_ramp(yval = float, 
                  nstep = float, nsteps = float,
                  xcenter = 0.1, slope = 2.5):

    """
    Employs a logistic ramp to the targeted yval

    Parameters
    ----------
    yval  : float
    
    nstep : float
    
    nsteps : float

    xcenter : float 
    inflection point on the logistic ramp
       
    slope : float 
    
    Returns
    -------
    yval * logistic_ramp : float
    modified yval
    
    """
    
    # Normalize step
    norm_step = nstep/nsteps
    
    # Compute logistic-ramp up
    nom = (1.0 - norm_step) * xcenter
    deo = (1.0 - xcenter) * norm_step
    
    # Compute logistic-ramp up
    if nstep != 0:
        
        # Compute nominator and denominator to be used
        # in logistic function
        nom = (1.0 - norm_step) * xcenter
        deo = (1.0 - xcenter) * norm_step
        
        # Compute amplitude
        Amp =  1.0 / (1.0 + (nom/deo)**slope)
            
    else:
        Amp = 0.0
        
    # Apply aplitude/ramp to yval
    return yval * Amp

def ramp_quintic(t, ramp_time):
    """
    C2 smooth ramp from 0 to 1 over time ramp_time.

    Returns
    -------
    r    :         float, ramp value
    r_integrated : float, integrated ramp value
    """
    
    if ramp_time <= 0.0:
        return 1.0, 0.0
    
    if t >= ramp_time:
        # Compute normalized ramp-time
        xi = ramp_time/ramp_time
        
        # Compute integration of the r
        r_integrated = 5.0/2.0 * xi**4 - 3.0 * xi**5 + xi**6
        
        return 1.0
        
    # Compute normalized ramp-time
    xi = t/ramp_time
    
    # Compute ramp and integrated value
    r = 10.0*xi**3 - 15.0*xi**4 + 6.0*xi**5
    r_integrated = 5.0/2.0 * xi**4 - 3.0 * xi**5 + xi**6
    
    return r
  
def d1ramp_quintic(t, ramp_time):
    """
    C2 smooth ramp from 0 to 1 over time ramp_time.

    Returns
    -------
    d1r    :  float, first time derivative
    """
    
    if ramp_time <= 0.0:
        return 0.0
    
    if t >= ramp_time:             
        return 0.0  
        
    # Compute normalized ramp-time
    xi = t/ramp_time
    
    # Compute first derivative to the quintic ramp
    d1r = (30.0*xi**2 - 60.0*xi**3 + 30.0*xi**4) / ramp_time
    
    return d1r
    
def d2ramp_quintic(t, ramp_time):
    """
    C2 smooth ramp from 0 to 1 over time ramp_time.

    Returns
    -------
    d2r    :  float, second time derivative
    """
    
    if ramp_time <= 0.0:
        return 0.0
    
    if t >= ramp_time:             
        return 0.0  
        
    # Compute normalized ramp-time
    xi = t/ramp_time
    
    # Compute first derivative to the quintic ramp
    d2r = (60.0*xi - 180.0*xi**2 + 120.0*xi**3) / (ramp_time**2)
    
    return d2r
    
def ramp_placeholder(t, ramp_time):
    return 1.0