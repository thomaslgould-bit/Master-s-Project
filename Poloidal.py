"""
"""
import numpy as np
import dedalus.public as d3
import logging
import sys
logger = logging.getLogger(__name__)


# Parameters
Ri, Ro = 0.9, 1.0
Ha = 0
nu = 1

Nphi, Ntheta, Nr = 1, 94 , 128
dealias = 1.0
stop_sim_time = 0.002
timestepper = d3.SBDF2
init_timestep = 1e-4
max_timestep =1e-3
dtype = np.float64
mesh = [1,8]

# Bases
coords = d3.SphericalCoordinates('phi', 'theta', 'r')
dist = d3.Distributor(coords, dtype=dtype, mesh=mesh)
shell = d3.ShellBasis(coords, shape=(Nphi, Ntheta, Nr), radii=(Ri, Ro), dealias=dealias, dtype=dtype)
sphere = shell.outer_surface
S2_basis = shell.S2_basis()

# Fields
A       = dist.VectorField (coords, name='A', bases=shell)
B       = dist.VectorField (coords, name='B', bases=shell)
tau_A   = dist.VectorField (coords, name='tau_A', bases=sphere)
tau_A1  = dist.VectorField (coords, name='tau_A1', bases=sphere)


phi1    = dist.Field       (name='phi1', bases=shell)
tau_phi = dist.Field       (name='tau_phi')
phi, theta, r = dist.local_grids(shell)


rvec = dist.VectorField(coords, bases=shell.radial_basis)
rvec['g'][2] = r

lift_basis = shell.derivative_basis(1)
lift = lambda A, n: d3.Lift(A, lift_basis, n)

ell_func = lambda ell: ell+1

gradB = d3.grad(B) + rvec*lift(tau_A1, -1)
#curlA = d3.curl(A) + rvec*lift(tau_A1, -1)
elleA = d3.SphericalEllProduct(A, coords, ell_func)
#A_potential_bc = d3.radial (gradA(r=Ro)) + elleA (r=Ro)/Ro

#ell_func_outer = lambda ell: ell+1
#ellp1mult = lambda A: d3.SphericalEllProduct(A, coords, ell_func_outer)

ell_func_outer = lambda ell: ell+1
ellp1mult = lambda A: d3.SphericalEllProduct(A, coords, ell_func_outer)

# Problem
problem = d3.IVP([B, tau_A, tau_A1,tau_phi, phi1], namespace=locals())
problem.add_equation ("dt(B) - nu * div(gradB)  + grad(phi1) + lift (tau_A,-1) - 1e-7*lap (lap( B)) = -Ha * curl(cross(curl(B), B))") #- Ha * cross(curl (A), lap (A))")
problem.add_equation ('trace(gradB) + tau_phi = 0')
#problem.add_equation ("div(A) + tau_phi = 0")
#problem.add_equation ("A_potential_bc = 0")
problem.add_equation ("integ(phi1) = 0")
#problem.add_equation ("angular(A(r=Ri))=0")
problem.add_equation ('phi1(r=Ri)=0')

problem.add_equation("radial(radial(grad(B)(r=1)) + ellp1mult(B)(r=1)/1.0) = 0",condition='ntheta!=0') ## vacuum
problem.add_equation("radial(curl(B)(r=1)) = 0",condition='ntheta!=0') ## vacuum

problem.add_equation("radial(B(r=Ri))=0")#,condition='ntheta!=0')
problem.add_equation("angular(curl(B)(r=Ri))=0")#,condition='ntheta!=0')

#problem.add_equation ("A(r)")
#problem.add_equation ('radial(grad(phi1)(r=Ri))=0')
#problem.add_equation ("rad")
#problem.add_equation ("angular(div(gradA)(r=Ri)) = 0")
#problem.add_equation ("angular(grad(phi1)(r=Ri))=0")
#problem.add_equation ("radial(curl(A)(r=Ri))=0")
#problem.add_equation ("angular(lap(A))(r=Ri)=0")
#problem.add_equation("A(r=Ri)=0")
#problem.add_equation("A(r=Ro)=0")
# Solver
solver = problem.build_solver(timestepper)
solver.stop_sim_time = stop_sim_time



# Initial conditions

#B.fill_random('g', seed=42, distribution='normal', scale=1e-4) ## Random noise

#A['g'][0] = (-62.35 + 126.4397 * r - 63.51 * r*r) / r / r * np.sin(theta)

#A['g'] = 0
#B['g'][0] = - 1e5 * (1.0 - r)**2 * (r - 0.9) * np.sin (theta) / r / 1.1
B['g'][0] = 0
B['g'][1] = ((1321*(r**(-1)) - (2970) + 1650*r) * np.sin(theta))/10.0
B['g'][2] = ((774*(r**(-2)) - (2642*(r**(-1))) + 2970 - 1100*r) * np.cos(theta))/10.0

#B['g'][1] = ((-108*(1/r)) + 219 - (110*r)) * np.sin(theta)
#B['g'][2] = ((-108*(1/r)) + 219 - (110*r)) * np.cos(theta)
#B['g'][0] = - 1e3 * (1.0 - r)**2 * np.sin (theta) / r / 1.1

#A['g'][:,:,:,0] = 0

#B = d3.curl(A)

print ('Field amplitude (max): ', np.max(B['g']))

# Analysis
#flux = er @ (-kappa*d3.grad(b) + u*b)
snapshots = solver.evaluator.add_file_handler('snapshots', iter=25, max_writes=200, mode='overwrite')
#snapshots.add_task(d3.curl(A)(r=(Ri+Ro)/2), scales=dealias, name='Bc', layout='c')
#snapshots.add_task(d3.curl(A),              scales=dealias, name='B')
snapshots.add_task(d3.curl(B), scales=dealias, name='J', layout = 'g')
snapshots.add_task(d3.div(B), scales=dealias, name='div(B)', layout = 'g')
snapshots.add_task(B, scales=dealias, name='Bc', layout = 'c')
#snapshots.add_tasks(solver.state, layout = 'g')
snapshots.add_tasks(solver.state)
#snapshots.add_task(flux(r=Ro), scales=dealias, name='flux_r_outer')
#snapshots.add_task(flux(r=Ri), scales=dealias, name='flux_r_inner')
#snapshots.add_task(flux(phi=0), scales=dealias, name='flux_phi_start')
#snapshots.add_task(flux(phi=3*np.pi/2), scales=dealias, name='flux_phi_end')

# CFL
CFL = d3.CFL(solver, initial_dt=init_timestep, cadence=50, safety=0.5, threshold=0.1,
             max_change=1.5, min_change=0.5, max_dt=max_timestep)
CFL.add_velocity(d3.curl(B))

# Flow properties
EM = d3.GlobalFlowProperty(solver, cadence=1)
EM.add_property(0.5 * B@B, name='EM')

# Main loop
try:
    logger.info('Starting main loop')
    while solver.proceed:
        timestep = CFL.compute_timestep()
        solver.step(timestep)
        if (solver.iteration-1) % 1 == 0:
            EM_v = EM.volume_integral('EM')
            logger.info('Iteration=%i, Time=%e, dt=%e, EM=%f' %(solver.iteration, solver.sim_time, timestep, EM_v))
except:
    logger.error('Exception raised, triggering end of main loop.')
    raise
finally:
    solver.log_stats()
