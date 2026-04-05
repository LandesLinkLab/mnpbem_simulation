import os
from pathlib import Path

args = {}

# ============================================================================
# STRUCTURE NAME
# ============================================================================
args['structure_name'] = 'au_dimer'


args['structure'] = 'connected_dimer_cube'

# --- Core Parameters ---
args['core_size'] = 47  # Size of each cube (nm)
args['gap'] = -0.1  # Surface-to-surface distance (nm)
args['rounding'] = 0.3  # Edge rounding parameter

# --- Materials ---
args['materials'] = ['gold']  # Single material for fused structure

# --- Mesh Density ---
args['mesh_density'] = 2  # element size in nm

# --- Transformations (Particle 2) ---
args['offset'] = [0, 0, 0]  # [x, y, z] shift for particle 2
args['tilt_angle'] = 0  # degrees
args['tilt_axis'] = [1, 0, 0]
args['rotation_angle'] = 0  # degrees (z-axis)

# --- Medium (Surrounding Environment) ---
args['medium'] = 'water'
args['refractive_index_paths'] = {
    # AgCl as constant refractive index
    'agcl': {'type': 'constant', 'epsilon': 2.02},
    'ito': {'type': 'constant', 'epsilon': 1.97**2}
}

args['use_substrate'] = True
args['substrate'] = {
    'material': 'ito',
    'position': -23.501,
}
