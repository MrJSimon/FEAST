
import numpy as np

def enforce(bounds, P, K):
    """
    Enforce (possibly non-zero) Dirichlet BCs directly on K and P.

    For each prescribed DOF:
      - zero the row & column
      - set diagonal to 1
      - set RHS to the prescribed value

    This makes the linear system enforce u[dof] = value exactly.

    Parameters
    ----------
    bounds : (n,3) array-like
        Each row: [node_id (1-based), direction (1=UX,2=UY,3=UZ), value]
    P : (ndof,) ndarray
    K : (ndof, ndof) ndarray

    Returns
    -------
    P, K : modified in-place and also returned.
    """
    for node_id, direction, value in bounds:
        # Set node id, subtract one for python syntax index from zero 
        node_id = int(node_id) - 1
        # Set direction 1,2,3 are in X,Y,Z directions respectively
        direction = int(direction)
        # Set the target node in pdof
        dof = 2*node_id + (direction - 1)  # direction 1->+0, 2->+1
        ## Enforce bounds
        K[dof, :] = 0.0
        K[:, dof] = 0.0
        K[dof, dof] = 1.0
        P[dof] = float(value)  # <- zero or non-zero allowed
    return P, K


def add_fixed_bc(bounds, vec, ndof = 2):
    """
    Dirichlet boundary conditions
    
    For every dof in bounds
      - set the vector to 0
    """
    
    if bounds is None or len(bounds) == 0:
        return vec
    
    for node_id, direction, _ in bounds:
        # Set node id, subtract one for python syntax index from zero 
        node_id = int(node_id) - 1
        # Set the target node
        dof = ndof * node_id + (int(direction) - 1)
        # Enforce the bounds
        vec[dof] = 0.0       
    return vec
   
def add_displacement_bc(bounds, vec, ndof = 2, ramp_value = 1.0):
    """
    Dirichlet boundary conditions
    
    For every dof in bounds
      - set the vector to 0
    """
    
    if bounds is None or len(bounds) == 0:
        return vec
    
    for node_id, direction, value in bounds:
        # Set node id, subtract one for python syntax index from zero 
        node_id = int(node_id) - 1
        # Set the target node
        dof = ndof * node_id + (int(direction) - 1)
        # Enforce the bounds
        vec[dof] = float(value) * ramp_value       
    return vec
   
def add_velocity_bc(bounds, vec, ndof = 2, ramp_value = 1):
    """
    Dirichlet boundary conditions
    
    For every dof in bounds
      - set the vector to 0
    """
    
    if bounds is None or len(bounds) == 0:
        return vec
    
    for node_id, direction, value in bounds:
        # Set node id, subtract one for python syntax index from zero 
        node_id = int(node_id) - 1
        # Set the target node
        dof = ndof * node_id + (int(direction) - 1)
        # Enforce the bounds
        
        try:
            vec[dof] = float(value) * ramp_value
        except ValueError as e:
            if "setting an array element with a sequence" in str(e):
                print(f"ERROR DETECTED: ramp_value is a {type(ramp_value)} with value {ramp_value}")
            else:
                raise e 
        
    return vec 
    
def add_acceleration_bc(bounds, vec, ndof = 2, ramp_value = 1):
    """
    Dirichlet boundary conditions
    
    For every dof in bounds
      - set the vector to 0
    """
    
    if bounds is None or len(bounds) == 0:
        return vec
    
    for node_id, direction, value in bounds:
        # Set node id, subtract one for python syntax index from zero 
        node_id = int(node_id) - 1
        # Set the target node
        dof = ndof * node_id + (int(direction) - 1)
        # Enforce the bounds
        vec[dof] = float(value) * ramp_value       
    return vec 
    
def add_force_bc(bounds, vec, ndof = 2, ramp_value = 1):
    """
    Dirichlet boundary conditions
    
    For every dof in bounds
      - set the vector to 0
    """
    
    if bounds is None or len(bounds) == 0:
        return vec
    
    for node_id, direction, value in bounds:
        # Set node id, subtract one for python syntax index from zero 
        node_id = int(node_id) - 1
        # Set the target node
        dof = ndof * node_id + (int(direction) - 1)
        # Enforce the bounds
        vec[dof] = float(value) * ramp_value    
    return vec
    
def modify_bounds(bounds, vec, ndof = 2, ramp_value = 1):
    
    # Initiate a copy of the boundary conditions to be modified
    # with the vector input
    bounds_modified = np.copy(bounds)
    
    # Initiate counter for number of bounds
    count = 0
    
    for node_id, direction, _ in bounds:
        # Set node id, subtract one for python syntax index from zero 
        node_id = int(node_id) - 1
        # Set the target node
        dof = ndof * node_id + (int(direction) - 1)        
        # Modify the boundary conditions
        bounds_modified[count,ndof] = vec[dof]
        # Update counter
        count = count + 1

    return bounds_modified
        
        
        
        
        
        
        
        
        
    
    