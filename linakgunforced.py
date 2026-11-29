"""

"""
import numpy as np
import dedalus.public as d3
from scipy.special import eval_legendre
import logging
logger = logging.getLogger(__name__)

# Parameters
Ri, Ro = 0.9, 1.0
Ha = 0.1
Bo = 1.0
eta_tor = 0.0
nu = 1

# Boundary forcing (NEW)
eps_f = 1e-3             # forcing amplitude of dB_r at r = Ri (B_0 itself has B_r up to 2.7 there)
wave = 'standing'        # 'standing' or 'travelling'
ell_f = 2                # Legendre degree for 'standing' (must be >= 1)
k_f = 4*np.pi            # wavenumber in z = cos(theta) for 'travelling' (4*pi = two wavelengths pole to pole)
Omega = 1500.0           # angular frequency (period 2*pi/Omega = 4.2e-3)

Nphi, Ntheta, Nr = 1, 94, 128
dealias = 1.0
stop_sim_time = 5e-3
timestepper = d3.SBDF2
dt_step = 1e-5
dtype = np.float64
mesh = [1, 8]            # use None for a single process
CHECK_OUTER_BC = True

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
Brf = dist.Field(name='Brf', bases=shell)         # NEW: prescribed boundary value (updated every step)
phi, theta, r = dist.local_grids(shell)

rvec = dist.VectorField(coords, bases=shell.radial_basis)
rvec['g'][2] = r

lift_basis = shell.derivative_basis(1)
lift = lambda A, n: d3.Lift(A, lift_basis, n)

gradB = d3.grad(dB) + rvec*lift(tau_A1, -1)

ell_func_outer = lambda ell: ell+1
ellp1mult = lambda A: d3.SphericalEllProduct(A, coords, ell_func_outer)

# Problem
problem = d3.IVP([dB, tau_A, tau_A1, tau_phi, phi1], namespace=locals())
problem.add_equation("dt(dB) - nu * div(gradB)  + grad(phi1) + lift (tau_A,-1)  = -Ha * curl(cross(curl(B_0), dB))-Ha * curl(cross(curl(dB), B_0))")
problem.add_equation('trace(gradB) + tau_phi = 0')
problem.add_equation("integ(phi1) = 0")
problem.add_equation('phi1(r=Ri)=0')
problem.add_equation("radial(radial(grad(dB)(r=1)) + ellp1mult(dB)(r=1)/1.0) = 0", condition='ntheta!=0')  # vacuum
problem.add_equation("radial(curl(dB)(r=1)) = 0", condition='ntheta!=0')                                  # vacuum
problem.add_equation("radial(dB(r=Ri)) = Brf(r=Ri)")           # CHANGED: forced core-crust boundary
problem.add_equation("angular(curl(dB)(r=Ri))=0")

solver = problem.build_solver(timestepper)
solver.stop_sim_time = stop_sim_time


def forcing(t):
    """Boundary value of dB_r on the local theta grid at time t (zero sphere average)."""
    if wave == 'standing':
        return eps_f * np.sin(Omega*t) * eval_legendre(ell_f, np.cos(theta))
    z = np.cos(theta)
    return eps_f * (np.sin(k_f*z - Omega*t) + np.sin(k_f)*np.sin(Omega*t)/k_f)


# Initial conditions
dB['g'] = 0.0                                                     # CHANGED: no random noise
Brf['g'] = forcing(0.0)

# Background B_0 (Akgun et al. 2013), as in linakgun.py
f_of_r = 35/8*r**2 - 21/4*r**4 + 15/8*r**6
alpha = f_of_r * np.sin(theta)**2
beta = np.where(alpha > 1.0, (alpha - 1.0)**2, 0.0)
B_0['g'][2] = Bo * 2.0 * (35/8 - 21/4*r**2 + 15/8*r**4) * np.cos(theta)
B_0['g'][1] = -Bo * (35/4 - 21*r**2 + 45/4*r**4) * np.sin(theta)
B_0['g'][0] = Bo * eta_tor * beta / (r * np.maximum(np.sin(theta), 1e-12))

print('Background |B_0| components (max abs): ', np.max(np.abs(B_0['g'])))

if CHECK_OUTER_BC:
    # Residual of your outer boundary condition evaluated on B_0 itself (should be ~0 if B_0 is vacuum-matched).
    try:
        res = d3.radial(d3.radial(d3.grad(B_0)(r=Ro)) + ellp1mult(B_0)(r=Ro)/Ro).evaluate()
        print('Outer-BC residual of B_0 (max abs): ', np.max(np.abs(res['g'])))
    except Exception as err:
        print('Could not evaluate the outer-BC residual:', err)

# Analysis
snapshots = solver.evaluator.add_file_handler('snapshots', iter=5, max_writes=400, mode='overwrite')
snapshots.add_task(d3.curl(dB), scales=dealias, name='J', layout='g')
snapshots.add_task(d3.div(dB), scales=dealias, name='div(dB)', layout='g')
snapshots.add_task(d3.div(B_0), scales=dealias, name='div(B_0)', layout='g')
snapshots.add_task(dB, scales=dealias, name='Bc', layout='c')        # read by plot_E_vs_l.py / plot_E_vs_n.py / growth_rate.py
snapshots.add_tasks(solver.state)

# Flow properties (energy of the PERTURBATION dB)
EM = d3.GlobalFlowProperty(solver, cadence=1)
EM.add_property(0.5 * dB@dB, name='EM')

# Main loop (fixed dt, no CFL)
try:
    logger.info('Starting main loop')
    while solver.proceed:
        Brf['g'] = forcing(solver.sim_time + dt_step)                     # boundary value at the new time level
        solver.step(dt_step)
        EM_v = EM.volume_integral('EM')
        logger.info('Iteration=%i, Time=%e, dt=%e, EM=%e' % (solver.iteration, solver.sim_time, dt_step, EM_v))
        if not np.isfinite(EM_v):
            logger.error('Non-finite energy, stopping.')
            break
except:
    logger.error('Exception raised, triggering end of main loop.')
    raise
finally:
    solver.log_stats()