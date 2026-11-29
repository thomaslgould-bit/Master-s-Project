"""

"""
import numpy as np
import dedalus.public as d3
import logging
import sys
logger = logging.getLogger(__name__)

# Parameters
Ri, Ro = 0.9, 1.0
Ha = 0.15                 
Bo = 1.0                 # NEW: amplitude of B_0 (paper's B_o); only Ha*Bo matters
eta_tor = 0.0            # NEW: toroidal strength (paper's eta_tor); 0 = purely poloidal
nu = 1

Nphi, Ntheta, Nr = 1, 94, 128
dealias = 1.0
stop_sim_time = 5e-3     # CHANGED (was 65e-5): about 300 steps
timestepper = d3.SBDF2
init_timestep = 1e-5
max_timestep = 1e-5
dtype = np.float64
mesh = [1, 8]

# Bases
coords = d3.SphericalCoordinates('phi', 'theta', 'r')
dist = d3.Distributor(coords, dtype=dtype, mesh=mesh)
shell = d3.ShellBasis(coords, shape=(Nphi, Ntheta, Nr), radii=(Ri, Ro), dealias=dealias, dtype=dtype)
sphere = shell.outer_surface

# Fields
B_0 = dist.VectorField(coords, name='B_0', bases=shell)
dB = dist.VectorField(coords, name='dB', bases=shell)
tau_A = dist.VectorField(coords, name='tau_A', bases=sphere)
tau_A1 = dist.VectorField(coords, name='tau_A1', bases=sphere)
phi1 = dist.Field(name='phi1', bases=shell)
tau_phi = dist.Field(name='tau_phi')
phi, theta, r = dist.local_grids(shell)

rvec = dist.VectorField(coords, bases=shell.radial_basis)
rvec['g'][2] = r

lift_basis = shell.derivative_basis(1)
lift = lambda A, n: d3.Lift(A, lift_basis, n)

gradB = d3.grad(dB) + rvec*lift(tau_A1, -1)

ell_func_outer = lambda ell: ell+1
ellp1mult = lambda A: d3.SphericalEllProduct(A, coords, ell_func_outer)

# Problem (unchanged)
problem = d3.IVP([dB, tau_A, tau_A1, tau_phi, phi1], namespace=locals())
problem.add_equation("dt(dB) - nu * div(gradB)  + grad(phi1) + lift (tau_A,-1)  = -Ha * curl(cross(curl(B_0), dB))-Ha * curl(cross(curl(dB), B_0))")
problem.add_equation('trace(gradB) + tau_phi = 0')
problem.add_equation("integ(phi1) = 0")
problem.add_equation('phi1(r=Ri)=0')
problem.add_equation("radial(radial(grad(dB)(r=1)) + ellp1mult(dB)(r=1)/1.0) = 0", condition='ntheta!=0')  # vacuum
problem.add_equation("radial(curl(dB)(r=1)) = 0", condition='ntheta!=0')                                  # vacuum
problem.add_equation("radial(dB(r=Ri))=0")
problem.add_equation("angular(curl(dB)(r=Ri))=0")

solver = problem.build_solver(timestepper)
solver.stop_sim_time = stop_sim_time

# Initial conditions
dB.fill_random('g', seed=42, distribution='normal', scale=1e-3)   # random noise
dB.low_pass_filter(shape=10)                                       # remove high-frequency noise

# CHANGED: background field from Akgun et al. (2013).  x = r/R and R = 1 here, so x = r.
#   alpha = f(x) sin^2(theta),  f(x) = 35/8 x^2 - 21/4 x^4 + 15/8 x^6   (eq 21, inside the star)
#   B_r     =  Bo * 2 f(x) cos(theta) / x^2   = Bo * 2 (35/8 - 21/4 x^2 + 15/8 x^4) cos(theta)
#   B_theta = -Bo * f'(x) sin(theta) / x      = -Bo * (35/4 - 21 x^2 + 45/4 x^4) sin(theta)
# These are the same expressions written without the division by x.
# At r = 1 they equal Bo*(2 cos(theta), sin(theta)): the dipole that the field continues into outside the star.
f_of_r = 35/8*r**2 - 21/4*r**4 + 15/8*r**6
alpha = f_of_r * np.sin(theta)**2
beta = np.where(alpha > 1.0, (alpha - 1.0)**2, 0.0)                # eq (23) with n = 2
B_0['g'][2] = Bo * 2.0 * (35/8 - 21/4*r**2 + 15/8*r**4) * np.cos(theta)
B_0['g'][1] = -Bo * (35/4 - 21*r**2 + 45/4*r**4) * np.sin(theta)
B_0['g'][0] = Bo * eta_tor * beta / (r * np.maximum(np.sin(theta), 1e-12))   # toroidal part (zero if eta_tor = 0)

print('Perturbation amplitude (max): ', np.max(dB['g']))
print('Background |B_0| components (max abs): ', np.max(np.abs(B_0['g'])))

# Analysis
snapshots = solver.evaluator.add_file_handler('snapshots', iter=5, max_writes=200, mode='overwrite')
snapshots.add_task(d3.curl(dB), scales=dealias, name='J', layout='g')
snapshots.add_task(d3.div(dB), scales=dealias, name='div(dB)', layout='g')
snapshots.add_task(d3.div(B_0), scales=dealias, name='div(B_0)', layout='g')    # NEW: should be round-off
snapshots.add_task(d3.lap(d3.lap(dB)), scales=dealias, name='llap(dB)', layout='g')
snapshots.add_task(dB, scales=dealias, name='Bc', layout='c')                  # read by plot_E_vs_l.py / plot_E_vs_n.py
snapshots.add_tasks(solver.state)

# CFL
CFL = d3.CFL(solver, initial_dt=init_timestep, cadence=50, safety=0.5, threshold=0.1,
             max_change=1.5, min_change=0.5, max_dt=max_timestep)
CFL.add_velocity(d3.curl(dB))

# Flow properties (energy of the PERTURBATION dB)
EM = d3.GlobalFlowProperty(solver, cadence=1)
EM.add_property(0.5 * dB@dB, name='EM')

# Main loop
try:
    logger.info('Starting main loop')
    while solver.proceed:
        timestep = CFL.compute_timestep()
        solver.step(timestep)
        if (solver.iteration-1) % 1 == 0:
            EM_v = EM.volume_integral('EM')
            logger.info('Iteration=%i, Time=%e, dt=%e, EM=%e' % (solver.iteration, solver.sim_time, timestep, EM_v))
except:
    logger.error('Exception raised, triggering end of main loop.')
    raise
finally:
    solver.log_stats()