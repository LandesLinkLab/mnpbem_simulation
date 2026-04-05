"""
Test Configuration: Advanced Dimer Cube
Au@Ag@AgCl Triple-Layer Dimer with constant AgCl refractive index
"""

import os
from pathlib import Path

args = {}

# ============================================================================
# STRUCTURE NAME
# ============================================================================
args['structure_name'] = 'au_dimer'

# ============================================================================
# ADVANCED DIMER CUBE - Au@Ag@AgCl
# ============================================================================
args['structure'] = 'advanced_dimer_cube'

# --- Core and Shells (inner → outer) ---
args['core_size'] = 47  # Au core: 30 nm
args['shell_layers'] = []  # [Ag: 5nm, AgCl: 3nm]

# --- Materials (inner → outer) ---
# AgCl will be defined as custom constant refractive index below
args['materials'] = ['gold']

# --- Per-Layer Rounding (inner → outer) ---
args['roundings'] = [0.3]  # [Au: round, Ag: medium, AgCl: sharp]
# OR use single value:
# args['rounding'] = 0.3

# --- Mesh Density ---
args['mesh_density'] = 2

# --- Dimer Configuration ---
args['gap'] = 0.4  # 5nm gap for strong coupling
args['offset'] = [0, 0, 0]  # End-to-end (no offset)
args['tilt_angle'] = 0  # 15° tilt
args['tilt_axis'] = [1, 0, 0] 
args['rotation_angle'] = 0  # No additional rotation

# ============================================================================
# MATERIALS
# ============================================================================

# --- Medium ---
args['medium'] = 'water'

# --- Custom Refractive Index: AgCl as constant ---
# AgCl: n ≈ 2.0, k ≈ 0 (transparent in visible range)
# Calculate epsilon = (n + ik)^2 = n^2 (since k≈0)
# For n=2.0: epsilon = 4.0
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
