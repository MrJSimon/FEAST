##############################################################################
##
## Author:      
##
## Description:
##
##############################################################################


## Load in modules
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution
from fea_library.mest_test_1 import mesh3
from fea_library.elements_2D_update import element_type_2D as u_elem
from fea_library.material_types_2D import u_mat_model_genpoly_plane_strain as u_mat
from fea_library.FEA_explicit_analysis_2D_UL_optimization import FEA_explicit
from fea_library.rampingFunctions import ramp_quintic as u_ramp
from fea_library.rampingFunctions import d1ramp_quintic as u_d1ramp
from fea_library.rampingFunctions import d2ramp_quintic as u_d2ramp
from fea_library.rampingFunctions import d2ramp_quintic as ramp_placeholder
from helper_library.parameter_identification_genpoly import identify_parameter_list_compressible
from helper_library.parameter_identification_genpoly import identify_parameter_list_incompressible
from data_preprocessing.data_augmentation import seperate_points
from data_preprocessing.data_augmentation import threshold_data_above, threshold_data_below, initiate_from_zero
from constituitive_laws.constituitive_law_generalized_polynomial import sigma_uniaxial_genpoly_incompressible_uniaxial_tension as sigma_reference

### ----------------------- Load in data ------------------------ ###    
# Load in data
data = np.loadtxt('data\\nominal_stress_strain_data_altair.txt')

# Set nominal strain, stress, and time
eps_n, sig_n, time_n = data[:,0], data[:,1], np.linspace(0,10,num = data.shape[0], endpoint = True)

### --------------------- Data augmentation --------------------- ###

# 1. Threshold data above using strain
time_n, sig_n, eps_n = threshold_data_above(time_n, sig_n, eps_n, thress = np.max(eps_n)+0.1)

# 2. Threshold data above using stress
time_n, eps_n, sig_n = threshold_data_below(time_n, eps_n, sig_n, thress = 0.0)

# 3. Get every n'th data points based on normalized thress  
eps_n, sig_n, time_n = seperate_points(Xj = eps_n, Yj = sig_n, Zj = time_n, thress = 0.0001); #idx = np.unique(idx) thress = 0.020 is good

# 4. Initiate from zero !!! NOTE remember to change this one to part three and use a more elaborate scheme. Should also include time.
eps_n, sig_n = initiate_from_zero(Xi = eps_n, Yi = sig_n)

## ---------------- Global parameters -----------------#

# Set node and node-ordering matrix
X, IX, _, _, _, _, _ = mesh3(Dy = None, Vy = 1, Ay = None, Fy = None)

# Set maximum length across gauge-section in the normal to the pulling direction
L0 = np.max(X[:,2]) - np.min(X[:,2])   # loading direction

## Get maximum strain
eps_max = np.max(eps_n)

# Set total simulation time, the total equivalent to the experiment and critical time-step dt
total_time, dt, alpha = 1.0*1.5, 0.001, 0.9

# Set ramping time
ramp_time = total_time*0.10

# Get equivalent displacement across the gauge section eps_n = delta_L/L0 <--> delta_L = eps_n * L0
disp = eps_max * L0

# Get the velocity during the test
Vy = disp/total_time

# Set node and node-ordering matrix
X, IX, fixed_bounds, displacement_bounds, velocity_bounds, acceleration_bounds, force_bounds = mesh3(Dy = None, Vy = Vy, Ay = None, Fy = None )

# Set number of gauss points
ng = 2

# Set thickness - should be done on an element to element basis !!!
thk = 1.0

# Set density
rho = 0.0011

## ---------------- Material optimization -----------------#
C_10 = 0.15812712010295402
C_20 = -0.001668848250682059
C_30 = 4.9358695618103305e-05
D_1_guess = 0.03802019567662945

# # Material parameters always present in the model
# con_param = ['C_10', 'C_20', 'C_30']

# Set identification parameters for optimization versus constant parameters
id_param_i = ['D_1']
id_param_j = ['C_10', 'C_20', 'C_30']

# Set initial guess
initial_guess = np.zeros(len(id_param_i))
initial_guess[0] = D_1_guess

# Set constant parameter vector
params_j = [C_10, C_20, C_30]

# Set numerical boundary conditions for the D_1
parameter_bounds = [(1e-11, 1.0)]

# Build argument input for optimization routine - follows the input for def ObjectiveFuntion
args = (id_param_i, params_j, id_param_j,
        FEA_explicit,
        X, IX, 
        fixed_bounds, 
        displacement_bounds,
        velocity_bounds,
        acceleration_bounds, 
        force_bounds,
        u_mat, u_elem,
        u_ramp, u_d1ramp, u_d2ramp, ramp_placeholder,
        thk, rho, ng,
        alpha, dt, total_time, ramp_time,
        sigma_reference)

# Create objective function for finite-element based material/calibration
def ObjectiveFunction(params_i, id_param_i,
                      params_j, id_param_j,
                      FEA_explicit_i,
                      X, IX,
                      fixed_bounds, 
                      displacement_bounds,
                      velocity_bounds,
                      acceleration_bounds, 
                      force_bounds,
                      u_mat, u_elem,
                      u_ramp, u_d1ramp, u_d2ramp, ramp_placeholder,
                      thk, rho, ng,
                      alpha, dt, total_time, ramp_time,
                      Yi_function, SSD_OLD = np.inf):
    
    # Identify all parameters before inserting into finite element solution
    # Initiate full parameter list in the following order: 
    # params_tot = ['C_10', 'C_01', 'C_20', 'C_02', 'C_11', 'C_30', 'C_03', 'C_12', 'C_21', 'D_1', 'D_2', 'D_3']
    params_tot = identify_parameter_list_compressible(params_i, id_param_i, 
                                                      params_j, id_param_j)
    
    # Initiate full parameter list in the following order: 
    # params_tot = ['C_10', 'C_01', 'C_20', 'C_02', 'C_11', 'C_30', 'C_03', 'C_12', 'C_21']
    params_tot_in = identify_parameter_list_incompressible(params_i, id_param_i, 
                                                           params_j, id_param_j)
    
    # Compute finite element solution
    FEA_solution = FEA_explicit_i(params_tot,
                                  X, IX,
                                  fixed_bounds,
                                  displacement_bounds,
                                  velocity_bounds,
                                  acceleration_bounds,
                                  force_bounds,
                                  u_mat, u_elem, 
                                  u_ramp,u_d1ramp, u_d2ramp, ramp_placeholder,
                                  thk = thk, rho = rho, ng = ng, 
                                  alpha = alpha, dt = dt, total_time = total_time, ramp_time = ramp_time)
       
    # Get history dependent values
    u_hist, f_hist, t_hist = FEA_solution.u_history, FEA_solution.f_history, FEA_solution.t_history
        
    # Check if the length of output is not equal to zero; in some scenarious this happens when the time-step is to big
    # compared to the total simulation time.
    if len(u_hist) != 0:
    
        # Reference dimensions
        L0 = np.max(X[:,2]) - np.min(X[:,2])   # loading direction
        W0 = np.max(X[:,1]) - np.min(X[:,1])   # loaded edge length
    
        ## Compute total force across the top nodes
        f_total = f_hist[:,3] + f_hist[:,7]

        ## Compute nominal strain
        Xj = u_hist[:,3]/L0
        
        ## Compute nominal stress
        Yj = f_total/(W0*thk)
        
        ## Set time history
        Zj = np.copy(t_hist)
        
        ## Index based on
        Xj, Yj, Zj = seperate_points(Xj = Xj, Yj = Yj, Zj = Zj, thress = 0.080);
        
        # Compute incompressible analytical results after optimization
        Yi = np.array([Yi_function(x_inc, params_tot_in) for x_inc in Xj]) 
        
        ## Compute sum of squared differences
        SSD = (1/len(Yi))*np.sum(np.sqrt((Yj-Yi)**2))  
       
    else:
    #except:
        #print('Moving away from solution due to insufficient data-point')
        SSD = 1e10
    return SSD

# Run the optimization
solution_optimization = differential_evolution(
    ObjectiveFunction, 
    bounds=parameter_bounds, 
    args=args,  
    maxiter=1,
    polish = False,
    disp=True,
    x0 = initial_guess# Optional: uses a local solver at the end to refine the result
)

# Get optimized model coefficients
model_coef_opt = solution_optimization.x

# Initiate full parameter list in the following order: 
# params_tot = ['C_10', 'C_01', 'C_20', 'C_02', 'C_11', 'C_30', 'C_03', 'C_12', 'C_21', D_1, D_2, D_3]
params_tot_n = identify_parameter_list_compressible(model_coef_opt, id_param_i, 
                                                    params_j,       id_param_j)

params_tot_o = identify_parameter_list_compressible([D_1_guess], id_param_i,
                                                       params_j,   id_param_j)

params_tot_i = identify_parameter_list_incompressible([], [],
                                                      params_j,   id_param_j)

# Compute finite element solution
FEA_solution_n = FEA_explicit(params_tot_n,
                              X, IX,
                              fixed_bounds,
                              displacement_bounds,
                              velocity_bounds,
                              acceleration_bounds,
                              force_bounds,
                              u_mat, u_elem, 
                              u_ramp,u_d1ramp, u_d2ramp, ramp_placeholder,
                              thk = thk, rho = rho, ng = ng, 
                              alpha = alpha, dt = dt, total_time = total_time, ramp_time = ramp_time)

# Compute finite element solution
FEA_solution_o = FEA_explicit(params_tot_o,
                              X, IX,
                              fixed_bounds,
                              displacement_bounds,
                              velocity_bounds,
                              acceleration_bounds,
                              force_bounds,
                              u_mat, u_elem, 
                              u_ramp,u_d1ramp, u_d2ramp, ramp_placeholder,
                              thk = thk, rho = rho, ng = ng, 
                              alpha = alpha, dt = dt, total_time = total_time, ramp_time = ramp_time)

# Get history dependent values
u_hist_n, f_hist_n = FEA_solution_n.u_history, FEA_solution_n.f_history
u_hist_o, f_hist_o = FEA_solution_o.u_history, FEA_solution_o.f_history

# Compute total force across the top nodes
f_total_n = f_hist_n[:,3] + f_hist_n[:,7]
f_total_o = f_hist_o[:,3] + f_hist_o[:,7]

# Compute mean displacement across the top nodes
u_top_n = 0.5 * (u_hist_n[:,3] + u_hist_n[:,7])
u_top_o = 0.5 * (u_hist_o[:,3] + u_hist_o[:,7])

# Reference dimensions
L0 = np.max(X[:,2]) - np.min(X[:,2])   # loading direction
W0 = np.max(X[:,1]) - np.min(X[:,1])   # loaded edge length

# FE nominal stress
sig_fea_nominal_n = f_total_n / (W0 * thk)
sig_fea_nominal_o = f_total_o / (W0 * thk)

# Fe nominal strain
eps_fea_nominal_n = u_top_n / L0
eps_fea_nominal_o = u_top_o / L0

# Compute incompressible analytical results after optimization
sig_uni = np.array([sigma_reference(x_inc, params_tot_i) for x_inc in eps_fea_nominal_n]) 

start, end = 0, -1
npoints = 40
plt.figure()
plt.plot(100*eps_fea_nominal_o[start:end:npoints], sig_fea_nominal_o[start:end:npoints], label='FEA before optimizaton',color='green',linewidth=4)
plt.plot(100*eps_fea_nominal_n[start:end:npoints], sig_uni[start:end:npoints], label='Analytical uniaxial',color='blue',linewidth=4)
plt.plot(100*eps_fea_nominal_n[start:end:npoints], sig_fea_nominal_n[start:end:npoints], label='FEA after optimization',color='red',linestyle='none',marker='o',alpha=0.5)
plt.plot(100*eps_n, sig_n, label='Data', color='black', linestyle=None, marker = '^', markersize=10, alpha=0.5)
plt.grid('on')
plt.xlabel('nominal strain [%] ')
plt.ylabel('nominal stress [Pa]')
plt.legend()
plt.show()