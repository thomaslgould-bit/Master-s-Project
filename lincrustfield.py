import h5py
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import griddata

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
    B = file['tasks/dB']
    num_writes = B.shape[0]
    print(f"Loaded snapshot with {num_writes} write(s). Field shape: {B.shape}")
    
    # Select write indices to plot (initial and final)
    indices = [0] if num_writes == 1 else [0, -1]
    
    for t_idx in indices:
        t_val = sim_time[t_idx]
        label = "initial" if t_idx == 0 else "final"
        
        # Squeeze out singleton dimensions (e.g., phi) -> shape: (component, theta, r)
        B_slice = np.squeeze(B[t_idx])
        
        # In spherical coords: component 0 = phi, 1 = theta, 2 = r
        B_phi = B_slice[0, :, :]
        B_theta = B_slice[1, :, :]
        B_r = B_slice[2, :, :]
        
        # 3. Create 2D curvilinear grid for pcolormesh (X, Z)
        THETA, R = np.meshgrid(theta, r, indexing='ij')
        X = R * np.sin(THETA)
        Z = R * np.cos(THETA)
        
        # Color mesh: Magnitude of field
        B_mag = np.sqrt(B_r**2 + B_theta**2 + B_phi**2)
        
        # 4. Convert field vectors to Cartesian components on the native grid
        Bx = B_r * np.sin(THETA) + B_theta * np.cos(THETA)
        Bz = B_r * np.cos(THETA) - B_theta * np.sin(THETA)
        
        # 5. Generate Plot
        fig, ax = plt.subplots(figsize=(6, 8))
        
        # Draw the background color mesh using original high-res coordinates
        mesh = ax.pcolormesh(X, Z, B_mag, shading='gouraud', cmap='viridis')
        cbar = plt.colorbar(mesh, ax=ax, label=r'Field Magnitude $|B|$')
        
        # 6. Interpolate to a regular Cartesian grid for streamplot
        n_grid = 150
        x_lin = np.linspace(X.min(), X.max(), n_grid)
        z_lin = np.linspace(Z.min(), Z.max(), n_grid)
        X_reg, Z_reg = np.meshgrid(x_lin, z_lin)
        
        points = np.column_stack((X.ravel(), Z.ravel()))
        Bx_reg = griddata(points, Bx.ravel(), (X_reg, Z_reg), method='linear', fill_value=0)
        Bz_reg = griddata(points, Bz.ravel(), (X_reg, Z_reg), method='linear', fill_value=0)
        
        # Mask regions outside the actual radial domain (r_min to r_max) to avoid edge artifacts
        R_reg = np.sqrt(X_reg**2 + Z_reg**2)
        mask = (R_reg < r.min()) | (R_reg > r.max())
        Bx_reg[mask] = np.nan
        Bz_reg[mask] = np.nan
        
        # 7. Plot streamlines instead of quiver
        ax.streamplot(x_lin, z_lin, Bx_reg, Bz_reg, color='white', density=1.5, linewidth=0.8, arrowsize=1.0)
        
        ax.set_aspect('equal')
        ax.set_title(f"Crust Magnetic Field ({label.title()}: t = {t_val:.2e})")
        ax.set_xlabel(r"$x / R_*$")
        ax.set_ylabel(r"$z / R_*$")
        
        out_name = f"crust_field_{label}.png"
        plt.savefig(out_name, dpi=200, bbox_inches='tight')
        print(f"Saved: {out_name}")
        plt.close()

print("Plotting complete! Open the saved PNG files from the VS Code sidebar.")