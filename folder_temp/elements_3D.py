##############################################################################
##
## Author:
##
## Description: 
##
##############################################################################


## Import modulues
import numpy as np
from numpy.linalg import inv


class element_type_3D:
    """ This class chooses the element type
        
    input
    ---------
    element_code: string (such as IPH8  ~ isoparametric_hexahedron_8node)
                                  IPH16 ~ isoparametric_hexahedron_16node)
    
    output
    ---------
    class structure: containing the following element attributes
    
    Number of element nodes: nen
    
    Number of local degrees of freedom pr. node: self.ldof
    
    element_type: class such as --> isoparametric_shapeH8
                                    isoparametric_shapeH16
    
    """
    
    def __init__(self,element_code):
        
        ## Get element attributes of isoparametric_hexahedron_shape8
        if element_code == 'IPH8':
            self.nen = 8
            self.ldof = 3
            self.element_type = isoparametric_shapeH8
        
        ## Get element attributes of isoparametric_hexahedron_shape16
        if element_code == 'IPH16':
            self.nen = 16
            self.ldof = 3
            self.element_type = isoparametric_shapeH16
    
class isoparametric_shapeH8:
    """
       Computes the strain-displacement matrix B for a 8-node
       isoparametric hexahedron (Q8) element at a given Gauss point.

       Node numbering (counter-clockwise):

          N5 o--------o N8          η
            /|       /|             ^
           / |    N7/ |             |
       N6 o--------o  |             |
          |  |N1   |  |N4           |
          |  o─----|--o             o-------> ξ
          | /      | /             /
          |/       |/             /  
       N2 o--------o N3          ζ

       Parameters
       ----------
       Xe : ndarray, shape (8, 3)
            Reference nodal coordinates.
            
       xe : ndarray, shape (8, 3)
            Current nodal coordinates.
            
       xi : float
            Natural coordinate xi.
            
       et : float
            Natural coordinate eta.
            
       ze : float
            Natural coordinate zeta.

       Returns
       -------
       class structure : containing the following element attributes
         
        N       : shape functions,                shape (8,)
        dN_dxi  : local derivatives,              shape (3,8)
        J0      : reference Jacobian,             shape (3,3)
        detJ0   : determinant of J0
        dN_dX   : gradients wrt reference coords, shape (2,4)
        j       : current Jacobian,               shape (3,3)
        detj    : determinant of j
        dN_dx   : gradients wrt current coords,   shape (2,4)
                      
                      
       """
    def __init__(self, Xe, xe, xi, et, ze): 
        # ------------------------------------------------------------------------
        # Step 1: Shape functions, natural coordinates ~ n
        # ------------------------------------------------------------------------
        self.N = self.shape_functions(xi,et,ze)
        
        # ------------------------------------------------------------------------
        # Step 2: Shape function derivatives, natural coordinates ~ n
        # ------------------------------------------------------------------------
        self.dNdn = self.shape_function_derivatives(xi,et,ze)
        
        # ------------------------------------------------------------------------
        # Step 3: Build Jacobian matrix (3x3)
        # ------------------------------------------------------------------------
        self.J0 = self.jacobian_matrix(Xe,self.dNdn) # Reference coordinate
        self.J  = self.jacobian_matrix(xe,self.dNdn) # Current   coordinate

        # ------------------------------------------------------------------------
        # Step 4: Compute determinant
        # ------------------------------------------------------------------------
        self.detJ0 = self.jacobian_determinant(self.J0)
        self.detJ  = self.jacobian_determinant(self.J)
        
        # ------------------------------------------------------------------------
        # Step 5: Compute inverse of Jacobian matrix, also known as Gamma
        # ------------------------------------------------------------------------
        self.invJ0 = self.jacobian_inverse(self.J0, self.detJ0)
        self.invJ  = self.jacobian_inverse(self.J, self.detJ)
        
        # ------------------------------------------------------------------------
        # Step 6: Return to physical derivatives
        # ------------------------------------------------------------------------
        self.dNdx0 = self.shape_function_derivatives_physical(self.dNdn, self.invJ0)
        self.dNdx  = self.shape_function_derivatives_physical(self.dNdn, self.invJ)
            
    @staticmethod
    def shape_functions(xi, et, ze):
        # Shape functions in local (ξ, η, ζ) coordinates
        N1 = 0.125 * (1.0 - xi) * (1.0 - et) * (1.0 - ze)
        N2 = 0.125 * (1.0 - xi) * (1.0 - et) * (1.0 + ze)
        N3 = 0.125 * (1.0 + xi) * (1.0 - et) * (1.0 + ze)
        N4 = 0.125 * (1.0 + xi) * (1.0 - et) * (1.0 - ze)
        N5 = 0.125 * (1.0 - xi) * (1.0 + et) * (1.0 - ze)
        N6 = 0.125 * (1.0 - xi) * (1.0 + et) * (1.0 + ze)
        N7 = 0.125 * (1.0 + xi) * (1.0 + et) * (1.0 + ze)
        N8 = 0.125 * (1.0 + xi) * (1.0 + et) * (1.0 - ze)
        return np.array([N1, N2, N3, N4, N5, N6, N7, N8], dtype=float)   
    
    @staticmethod
    def shape_function_derivatives(xi, et, ze):        
        # Derivative of shape function with respect to ξ
        d1xi = -((1 - et)*(1 - ze))*0.125
        d2xi = -((1 - et)*(1 + ze))*0.125
        d3xi =  ((1 - et)*(1 + ze))*0.125
        d4xi =  ((1 - et)*(1 - ze))*0.125
        d5xi = -((1 + et)*(1 - ze))*0.125
        d6xi = -((1 + et)*(1 + ze))*0.125
        d7xi =  ((1 + et)*(1 + ze))*0.125
        d8xi =  ((1 + et)*(1 - ze))*0.125        
        # Derivative of shape function with respect to η
        d1et = -((1 - xi)*(1 - ze))*0.125
        d2et = -((1 - xi)*(1 + ze))*0.125
        d3et = -((1 + xi)*(1 + ze))*0.125
        d4et = -((1 + xi)*(1 - ze))*0.125
        d5et =  ((1 - xi)*(1 - ze))*0.125
        d6et =  ((1 - xi)*(1 + ze))*0.125
        d7et =  ((1 + xi)*(1 + ze))*0.125
        d8et =  ((1 + xi)*(1 - ze))*0.125        
        # Derivative of shape function with respect to zeta
        d1ze = -((1 - xi)*(1 - et))*0.125
        d2ze =  ((1 - xi)*(1 - et))*0.125
        d3ze =  ((1 - et)*(1 + xi))*0.125
        d4ze = -((1 - et)*(1 + xi))*0.125
        d5ze = -((1 - xi)*(1 + et))*0.125
        d6ze =  ((1 - xi)*(1 + et))*0.125
        d7ze =  ((1 + et)*(1 + xi))*0.125
        d8ze = -((1 + et)*(1 + xi))*0.125            
        # Each row: derivative w.r.t ξ (row 0) or η (row 1) or zeta (row 2)
        # Each column: corresponds to a node
        dN = np.array([
            [d1xi, d2xi, d3xi, d4xi, d5xi, d6xi, d7xi, d8xi],
            [d1et, d2et, d3et, d4et, d5et, d6et, d7et, d8et],
            [d1ze, d2ze, d3ze, d4ze, d5ze, d6ze, d7ze, d8ze]
        ])       
        return dN
    
    @staticmethod
    def jacobian_matrix(xe, dNdn):
        return dNdn @ xe
    
    @staticmethod
    def jacobian_determinant(Jmat):
        # Compute 2x2 determiant equivalent to np.linalg.det(Jmat)
        jdet = np.linalg.det(Jmat)
        # Check determinant
        if jdet <= 0.0:
           #print('Wonky element')
           return 1.0e-18
        else:
           return jdet
           
    @staticmethod
    def jacobian_inverse(Jmat, jdet):
        return np.linalg.inv(Jmat) 
    
    @staticmethod
    def shape_function_derivatives_physical(dNdn, invJ):
        return invJ@dNdn
        
# # %% Testing of element shapes

# ## H8 element for testing
# ## Cube element (side 2), node order 1-2-3-4-5-6-7-8
# x = np.array([0, 0, 2, 2, 0, 0, 2, 2], dtype=float)
# y = np.array([0, 0, 0, 0, 2, 2, 2, 2], dtype=float)
# z = np.array([0, 2, 2, 0, 0, 2, 2, 0], dtype=float)
# Xe = np.column_stack((x, y, z))          # shape (8, 3)

# xi = et = ze = 0.57735                   # 2x2x2 Gauss point

# element_type = isoparametric_shapeH8(Xe, Xe, xi, et, ze)   # reference = current
# N     = element_type.N
# dNdn  = element_type.dNdn
# J     = element_type.J
# detJ  = element_type.detJ
# dNdx  = element_type.dNdx

# print("N.shape    =", N.shape)       # -> (8,)
# print("dNdn.shape =", dNdn.shape)    # -> (3, 8)
# print("J.shape    =", J.shape)       # -> (3, 3)
# print("dNdx.shape =", dNdx.shape)    # -> (3, 8)
# print("sum(N)     =", N.sum())       # -> 1.0
# print("J          =\n", J)           # -> identity matrix
# print("detJ       =", detJ)          # -> 1.0

# # Gradient of the coordinate fields must be the unit vectors
# print("grad x =", dNdx @ x)          # -> [1. 0. 0.]
# print("grad y =", dNdx @ y)          # -> [0. 1. 0.]
# print("grad z =", dNdx @ z)          # -> [0. 0. 1.]