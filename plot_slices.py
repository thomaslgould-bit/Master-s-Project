import h5py
import numpy as np
import matplotlib.pyplot as plt

filename = "snapshots/snapshots_s1.h5"

with h5py.File(filename, mode='r') as file:
    scales = file['scales']
    
    # 1. Identify coordinate datasets using the Dedalus hash prefixes
    r_key = next((k for k in scales.keys() if k.startswith('r')), None)
    th_key = next((k for k in scales.keys() if k.startswith('theta')), None)
    
    if r_key is None or th_key is None:
        raise KeyError(f"Could not find r or theta in scales: {list(scales.keys())}")
        
    # Read the coordinate arrays directly as datasets
    r = scales[r_key][:]
    theta = scales[th_key][:]
    sim_time = scales['sim_time'][:]
    
    # 2. Extract magnetic field dataset
    B = file['tasks/B']
    num_writes = B.shape[0]
    print(f"Loaded snapshot with {num_writes} write(s). Field shape: {B.shape}")
    
    # Select write indices to plot (initial and final)
    indices = [0] if num_writes == 1 else [0, num_writes - 1]
    
    for t_idx in indices:
        t_val = sim_time[t_idx]
        label = "initial" if t_idx == 0 else "final"
        
        # Squeeze out singleton dimensions (e.g., phi) -> shape: (component, theta, r)
        B_slice = np.squeeze(B[t_idx])
        
        # In spherical coords: component 0 = phi, 1 = theta, 2 = r
        B_phi = B_slice[0, :, :]
        B_theta = B_slice[1, :, :]
        B_r = B_slice[2, :, :]
        
        # 3. Create 2D Cartesian grid for the meridional cut (X, Z)
        THETA, R = np.meshgrid(theta, r, indexing='ij')
        X = R * np.sin(THETA)
        Z = R * np.cos(THETA)
        
        # 4. Generate Plot
        fig, ax = plt.subplots(figsize=(6, 8))
        
        # Color mesh: Magnitude of poloidal field |B_pol|
        B_mag = np.sqrt(B_r**2 + B_theta**2)
        B_mag = B_phi
        mesh = ax.pcolormesh(X, Z, B_mag, shading='gouraud', cmap='viridis')
        cbar = plt.colorbar(mesh, ax=ax, label=r'Poloidal Field Magnitude $|B_{\mathrm{pol}}|$')
        
        # Convert field vectors to Cartesian components for quiver arrows
        Bx = B_r * np.sin(THETA) + B_theta * np.cos(THETA)
        Bz = B_r * np.cos(THETA) - B_theta * np.sin(THETA)
        
        # Downsample more aggressively in r (second index) and theta (first index)
        skip = (slice(None, None, 6), slice(None, None, 16))
        ax.quiver(X[skip], Z[skip], Bx[skip], Bz[skip], color='white', scale=15, width=0.005)
        
        ax.set_aspect('equal')
        ax.set_title(f"Crust Magnetic Field ({label.title()}: t = {t_val:.2e})")
        ax.set_xlabel(r"$x / R_*$")
        ax.set_ylabel(r"$z / R_*$")
        
        out_name = f"crust_field_{label}.png"
        plt.savefig(out_name, dpi=200, bbox_inches='tight')
        print(f"Saved: {out_name}")
        plt.close()

print("Plotting complete! Open the saved PNG files from the VS Code sidebar.")