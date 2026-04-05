#!/usr/bin/env python3
"""
Normalized Field Plotter for Core-Shell Rod Simulations

각 코어 사이즈 그룹 내에서 field colorbar를 통일하여 비교 가능한 plot 생성.
기존 visualizer가 생성하는 모든 field plot을 normalized 버전으로 재생성.

Usage:
    python plot_normalized_fields.py [--base-dir /path/to/ho_rods] [--dpi 300]
"""

import os
import sys
import re
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Circle, Rectangle


# ============================================================================
# Data loading
# ============================================================================

def load_config_from_snapshot(sim_dir):
    """config_snapshot.py에서 args dict를 로드."""
    snapshot = os.path.join(sim_dir, 'config_snapshot.py')
    if not os.path.exists(snapshot):
        return None
    ns = {}
    with open(snapshot) as f:
        exec(f.read(), {'os': os, 'Path': Path}, ns)
    return ns.get('args', None)


def load_field_from_mat(mat_path):
    """simulation_results.mat에서 field 데이터 로드."""
    mat_data = sio.loadmat(mat_path, struct_as_record=False, squeeze_me=True)
    if 'results' not in mat_data:
        return []

    results = mat_data['results']
    if not hasattr(results, 'fields'):
        return []

    fields_struct = results.fields
    if not isinstance(fields_struct, np.ndarray):
        fields_struct = [fields_struct]

    field_list = []
    for item in fields_struct:
        fd = {}
        fd['wavelength'] = float(item.wavelength)
        fd['x_grid'] = np.atleast_2d(np.array(item.x_grid, dtype=float))
        fd['y_grid'] = np.atleast_2d(np.array(item.y_grid, dtype=float))
        fd['z_grid'] = np.atleast_2d(np.array(item.z_grid, dtype=float))

        # Enhancement & intensity
        for key in ['enhancement', 'intensity',
                    'enhancement_ext', 'enhancement_int',
                    'intensity_ext', 'intensity_int']:
            if hasattr(item, key):
                arr = np.array(getattr(item, key), dtype=float)
                if np.iscomplexobj(arr):
                    arr = np.abs(arr)
                fd[key] = arr

        # Metadata
        if hasattr(item, 'polarization_idx'):
            fd['polarization_idx'] = int(item.polarization_idx)
        else:
            fd['polarization_idx'] = 0

        if hasattr(item, 'polarization'):
            fd['polarization'] = np.array(item.polarization)

        if hasattr(item, 'wavelength_idx'):
            fd['wavelength_idx'] = int(item.wavelength_idx)

        field_list.append(fd)

    return field_list


# ============================================================================
# Geometry cross-section (rod/core_shell_rod)
# ============================================================================

def get_rod_cross_sections(config):
    """rod 또는 core_shell_rod의 xz-plane 단면."""
    structure = config.get('structure', '')
    sections = []

    if structure == 'rod':
        r = config.get('diameter', 0) / 2.0
        h = config.get('height', 0)
        half_h = h / 2.0
        sections.append({'type': 'rectangle',
                         'bounds': [-r, r, -half_h + r, half_h - r]})
        sections.append({'type': 'circle', 'center': (0, half_h - r), 'radius': r})
        sections.append({'type': 'circle', 'center': (0, -(half_h - r)), 'radius': r})

    elif structure == 'core_shell_rod':
        core_r = config.get('core_diameter', 0) / 2.0
        shell_t = config.get('shell_thickness', 0)
        total_r = core_r + shell_t
        h = config.get('height', 0)
        half_h = h / 2.0
        core_h = h - 2 * shell_t
        core_half_h = core_h / 2.0

        # Shell (outer)
        sections.append({'type': 'rectangle',
                         'bounds': [-total_r, total_r, -half_h + total_r, half_h - total_r]})
        sections.append({'type': 'circle', 'center': (0, half_h - total_r), 'radius': total_r})
        sections.append({'type': 'circle', 'center': (0, -(half_h - total_r)), 'radius': total_r})

        # Core (inner)
        sections.append({'type': 'rectangle',
                         'bounds': [-core_r, core_r, -core_half_h + core_r, core_half_h - core_r]})
        sections.append({'type': 'circle', 'center': (0, core_half_h - core_r), 'radius': core_r})
        sections.append({'type': 'circle', 'center': (0, -(core_half_h - core_r)), 'radius': core_r})

    return sections


def draw_boundary(ax, section):
    """단면 경계선 그리기."""
    if section['type'] == 'circle':
        ax.add_patch(Circle(section['center'], section['radius'],
                            fill=False, edgecolor='gray', linestyle='--', linewidth=1.5))
    elif section['type'] == 'rectangle':
        x0, x1, y0, y1 = section['bounds']
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0,
                                fill=False, edgecolor='gray', linestyle='--', linewidth=1.5))


def draw_boundaries(ax, config):
    """config 기반 geometry overlay."""
    for sec in get_rod_cross_sections(config):
        draw_boundary(ax, sec)


# ============================================================================
# Helpers
# ============================================================================

def determine_plane(x_grid, y_grid, z_grid):
    """2D plane 판별 및 extent."""
    x_grid = np.atleast_2d(x_grid)
    y_grid = np.atleast_2d(y_grid)
    z_grid = np.atleast_2d(z_grid)

    if len(np.unique(y_grid)) == 1:
        return 'xz', [x_grid.min(), x_grid.max(), z_grid.min(), z_grid.max()], 'x (nm)', 'z (nm)'
    elif len(np.unique(z_grid)) == 1:
        return 'xy', [x_grid.min(), x_grid.max(), y_grid.min(), y_grid.max()], 'x (nm)', 'y (nm)'
    elif len(np.unique(x_grid)) == 1:
        return 'yz', [y_grid.min(), y_grid.max(), z_grid.min(), z_grid.max()], 'y (nm)', 'z (nm)'
    else:
        return '3d', [x_grid.min(), x_grid.max(), y_grid.min(), y_grid.max()], 'x (nm)', 'y (nm)'


def format_pol(pol_vec):
    if pol_vec is None:
        return ''
    v = np.round(pol_vec, 3)
    return f"[{v[0]:.0f} {v[1]:.0f} {v[2]:.0f}]"


def prepare_enhancement(enh, x_grid, y_grid, z_grid):
    """enhancement 배열을 2D plot용으로 reshape/transpose."""
    if enh.ndim == 0:
        return np.array([[enh.item()]])
    if enh.ndim == 1:
        n_x = len(np.unique(x_grid))
        n_z = len(np.unique(z_grid))
        n_y = len(np.unique(y_grid))
        if len(np.unique(y_grid)) == 1:  # xz plane
            try:
                enh = enh.reshape(n_z, n_x)
            except ValueError:
                enh = enh.reshape(-1, 1)
        elif len(np.unique(z_grid)) == 1:  # xy plane
            try:
                enh = enh.reshape(n_y, n_x)
            except ValueError:
                enh = enh.reshape(-1, 1)

    # Transpose fix for xz plane
    n_unique_x = len(np.unique(x_grid))
    n_unique_z = len(np.unique(z_grid))
    n_unique_y = len(np.unique(y_grid))
    if len(np.unique(y_grid)) == 1:
        if enh.shape == (n_unique_x, n_unique_z):
            enh = enh.T
    elif len(np.unique(z_grid)) == 1:
        if enh.shape == (n_unique_x, n_unique_y):
            enh = enh.T

    return enh


def safe_log_limits(data_masked, group_vmax):
    """Log scale용 vmin/vmax 계산."""
    valid = data_masked.compressed()
    positive = valid[valid > 0] if len(valid) > 0 else np.array([1.0])
    vmin = max(np.percentile(positive, 5), 0.1) if len(positive) > 0 else 0.1
    vmax = group_vmax
    if vmin >= vmax:
        vmin = vmax / 100
    return vmin, vmax


def make_filename(prefix, wl_idx, pol_idx, plane_type):
    if wl_idx is not None:
        return f'{prefix}_wl{wl_idx}_pol{pol_idx+1}_{plane_type}'
    else:
        return f'{prefix}_pol{pol_idx+1}_{plane_type}'


# ============================================================================
# Plot functions (각각 기존 visualizer 대응)
# ============================================================================

def plot_enhancement(fd, config, vmax_enh, out_dir, sim_name, dpi):
    """1. Enhancement: Linear + Log (2-panel) — 기존 _plot_field_enhancement 대응."""
    enh = prepare_enhancement(fd['enhancement'].copy(), fd['x_grid'], fd['y_grid'], fd['z_grid'])
    enh_m = np.ma.masked_invalid(enh)
    plane, extent, xl, yl = determine_plane(fd['x_grid'], fd['y_grid'], fd['z_grid'])
    pol_idx = fd.get('polarization_idx', 0)
    wl_idx = fd.get('wavelength_idx')
    wl = fd['wavelength']
    pol_label = f"Pol{format_pol(fd.get('polarization'))}" if 'polarization' in fd else f"Pol {pol_idx+1}"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Linear
    im1 = ax1.imshow(enh_m, extent=extent, origin='lower', cmap='hot', aspect='auto',
                     vmin=0, vmax=vmax_enh)
    ax1.set_xlabel(xl); ax1.set_ylabel(yl)
    ax1.set_title(f'{sim_name} | Linear (normalized)\nλ = {wl:.1f} nm, {pol_label}',
                  fontsize=11, fontweight='bold')
    cbar1 = plt.colorbar(im1, ax=ax1); cbar1.set_label('|E|²/|E₀|²')
    draw_boundaries(ax1, config)

    # Log
    vmin_log, vmax_log = safe_log_limits(enh_m, vmax_enh)
    im2 = ax2.imshow(enh_m, extent=extent, origin='lower', cmap='hot', aspect='auto',
                     norm=LogNorm(vmin=vmin_log, vmax=vmax_log))
    ax2.set_xlabel(xl); ax2.set_ylabel(yl)
    ax2.set_title(f'{sim_name} | Log (normalized)\nλ = {wl:.1f} nm, {pol_label}',
                  fontsize=11, fontweight='bold')
    cbar2 = plt.colorbar(im2, ax=ax2); cbar2.set_label('|E|²/|E₀|²')
    draw_boundaries(ax2, config)

    plt.tight_layout()
    fname = make_filename('field_enhancement_normalized', wl_idx, pol_idx, plane)
    fpath = os.path.join(out_dir, f'{fname}.png')
    fig.savefig(fpath, dpi=dpi, bbox_inches='tight'); plt.close(fig)
    return fpath


def plot_intensity(fd, config, vmax_int, out_dir, sim_name, dpi):
    """2. Intensity: Log scale (1-panel) — 기존 _plot_field_intensity 대응."""
    if 'intensity' not in fd or fd['intensity'] is None:
        return None

    intensity = prepare_enhancement(fd['intensity'].copy(), fd['x_grid'], fd['y_grid'], fd['z_grid'])
    int_m = np.ma.masked_invalid(intensity)
    plane, extent, xl, yl = determine_plane(fd['x_grid'], fd['y_grid'], fd['z_grid'])
    pol_idx = fd.get('polarization_idx', 0)
    wl_idx = fd.get('wavelength_idx')
    wl = fd['wavelength']
    pol_label = f"Pol{format_pol(fd.get('polarization'))}" if 'polarization' in fd else f"Pol {pol_idx+1}"

    fig, ax = plt.subplots(figsize=(9, 7))

    vmin_log, vmax_log = safe_log_limits(int_m, vmax_int)
    im = ax.imshow(int_m, extent=extent, origin='lower', cmap='inferno', aspect='auto',
                   norm=LogNorm(vmin=vmin_log, vmax=vmax_log))
    ax.set_xlabel(xl); ax.set_ylabel(yl)
    ax.set_title(f'{sim_name} | Intensity (normalized)\nλ = {wl:.1f} nm, {pol_label}',
                 fontsize=12, fontweight='bold')
    cbar = plt.colorbar(im, ax=ax); cbar.set_label('|E|² (a.u.)')
    draw_boundaries(ax, config)

    plt.tight_layout()
    fname = make_filename('field_intensity_normalized', wl_idx, pol_idx, plane)
    fpath = os.path.join(out_dir, f'{fname}.png')
    fig.savefig(fpath, dpi=dpi, bbox_inches='tight'); plt.close(fig)
    return fpath


def plot_separate(fd, config, vmax_enh, out_dir, sim_name, dpi):
    """3. Separate: External | Internal (2-panel) — 기존 _plot_field_separate 대응."""
    if 'enhancement_ext' not in fd or 'enhancement_int' not in fd:
        return None

    enh_ext = prepare_enhancement(fd['enhancement_ext'].copy(), fd['x_grid'], fd['y_grid'], fd['z_grid'])
    enh_int = prepare_enhancement(fd['enhancement_int'].copy(), fd['x_grid'], fd['y_grid'], fd['z_grid'])
    ext_m = np.ma.masked_invalid(enh_ext)
    int_m = np.ma.masked_invalid(enh_int)
    plane, extent, xl, yl = determine_plane(fd['x_grid'], fd['y_grid'], fd['z_grid'])
    pol_idx = fd.get('polarization_idx', 0)
    wl_idx = fd.get('wavelength_idx')
    wl = fd['wavelength']
    pol_label = f"Pol{format_pol(fd.get('polarization'))}" if 'polarization' in fd else f"Pol {pol_idx+1}"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    for ax, data, title in [(ax1, ext_m, 'External'), (ax2, int_m, 'Internal')]:
        im = ax.imshow(data, extent=extent, origin='lower', cmap='hot', aspect='auto',
                       vmin=0, vmax=vmax_enh)
        ax.set_xlabel(xl); ax.set_ylabel(yl)
        ax.set_title(f'{sim_name} | {title} (normalized)\nλ = {wl:.1f} nm, {pol_label}',
                     fontsize=11, fontweight='bold')
        cbar = plt.colorbar(im, ax=ax); cbar.set_label('|E|²/|E₀|²')
        draw_boundaries(ax, config)
        n_valid = np.sum(np.isfinite(data))
        ax.text(0.02, 0.98, f'Valid: {n_valid} pts', transform=ax.transAxes, fontsize=9,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()
    fname = make_filename('field_enhancement_separate_normalized', wl_idx, pol_idx, plane)
    fpath = os.path.join(out_dir, f'{fname}.png')
    fig.savefig(fpath, dpi=dpi, bbox_inches='tight'); plt.close(fig)
    return fpath


def plot_comparison(fd, config, vmax_enh, out_dir, sim_name, dpi):
    """4. Comparison: Ext | Int | Merged (3-panel) — 기존 _plot_field_comparison 대응."""
    if 'enhancement_ext' not in fd or 'enhancement_int' not in fd:
        return None

    enh_ext = prepare_enhancement(fd['enhancement_ext'].copy(), fd['x_grid'], fd['y_grid'], fd['z_grid'])
    enh_int = prepare_enhancement(fd['enhancement_int'].copy(), fd['x_grid'], fd['y_grid'], fd['z_grid'])
    enh_merged = prepare_enhancement(fd['enhancement'].copy(), fd['x_grid'], fd['y_grid'], fd['z_grid'])

    plane, extent, xl, yl = determine_plane(fd['x_grid'], fd['y_grid'], fd['z_grid'])
    pol_idx = fd.get('polarization_idx', 0)
    wl_idx = fd.get('wavelength_idx')
    wl = fd['wavelength']
    pol_label = f"Pol{format_pol(fd.get('polarization'))}" if 'polarization' in fd else f"Pol {pol_idx+1}"

    fig, axes = plt.subplots(1, 3, figsize=(22, 6))
    titles = ['External', 'Internal', 'Merged']
    datasets = [enh_ext, enh_int, enh_merged]

    for ax, data, title in zip(axes, datasets, titles):
        data_m = np.ma.masked_invalid(data)
        im = ax.imshow(data_m, extent=extent, origin='lower', cmap='hot', aspect='auto',
                       vmin=0, vmax=vmax_enh)
        ax.set_xlabel(xl); ax.set_ylabel(yl)
        ax.set_title(f'{sim_name} | {title} (normalized)\nλ = {wl:.1f} nm, {pol_label}',
                     fontsize=11, fontweight='bold')
        cbar = plt.colorbar(im, ax=ax); cbar.set_label('|E|²/|E₀|²', fontsize=10)
        draw_boundaries(ax, config)
        n_valid = np.sum(np.isfinite(data))
        ax.text(0.02, 0.98, f'Valid: {n_valid} pts', transform=ax.transAxes, fontsize=9,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()
    fname = make_filename('field_enhancement_comparison_normalized', wl_idx, pol_idx, plane)
    fpath = os.path.join(out_dir, f'{fname}.png')
    fig.savefig(fpath, dpi=dpi, bbox_inches='tight'); plt.close(fig)
    return fpath


def plot_overlay(fd, config, vmax_enh, out_dir, sim_name, dpi):
    """5. Overlay: Ext heatmap + Int scatter — 기존 _plot_field_overlay 대응."""
    if 'enhancement_ext' not in fd or 'enhancement_int' not in fd:
        return None

    enh_ext = prepare_enhancement(fd['enhancement_ext'].copy(), fd['x_grid'], fd['y_grid'], fd['z_grid'])
    enh_int = prepare_enhancement(fd['enhancement_int'].copy(), fd['x_grid'], fd['y_grid'], fd['z_grid'])
    ext_m = np.ma.masked_invalid(enh_ext)

    plane, extent, xl, yl = determine_plane(fd['x_grid'], fd['y_grid'], fd['z_grid'])
    pol_idx = fd.get('polarization_idx', 0)
    wl_idx = fd.get('wavelength_idx')
    wl = fd['wavelength']
    pol_label = f"Pol{format_pol(fd.get('polarization'))}" if 'polarization' in fd else f"Pol {pol_idx+1}"

    fig, ax = plt.subplots(figsize=(12, 9))

    # External heatmap (normalized)
    im_ext = ax.imshow(ext_m, extent=extent, origin='lower', cmap='hot', aspect='auto',
                       vmin=0, vmax=vmax_enh, alpha=0.7)

    # Internal scatter
    x_grid = fd['x_grid']
    y_grid = fd['y_grid']
    z_grid = fd['z_grid']
    mask_int = np.isfinite(enh_int) & (enh_int > 0)

    if np.any(mask_int):
        if plane == 'xz':
            x_pts, y_pts = x_grid[mask_int], z_grid[mask_int]
        elif plane == 'xy':
            x_pts, y_pts = x_grid[mask_int], y_grid[mask_int]
        elif plane == 'yz':
            x_pts, y_pts = y_grid[mask_int], z_grid[mask_int]
        else:
            x_pts, y_pts = x_grid[mask_int], y_grid[mask_int]

        vals_int = enh_int[mask_int]
        scatter = ax.scatter(x_pts, y_pts, c=vals_int, cmap='viridis', s=20,
                            vmin=0, vmax=vmax_enh,
                            edgecolors='black', linewidth=0.3, alpha=0.9,
                            label=f'Internal ({len(x_pts)} pts)')
        cbar_int = plt.colorbar(scatter, ax=ax, pad=0.12)
        cbar_int.set_label('|E|²/|E₀|² (Internal)')

    cbar_ext = plt.colorbar(im_ext, ax=ax)
    cbar_ext.set_label('|E|²/|E₀|² (External)')

    draw_boundaries(ax, config)
    ax.set_xlabel(xl); ax.set_ylabel(yl)
    ax.set_title(f'{sim_name} | Overlay (normalized)\nλ = {wl:.1f} nm, {pol_label}',
                 fontsize=12, fontweight='bold')
    if np.any(mask_int):
        ax.legend(loc='upper right', fontsize=10)

    plt.tight_layout()
    fname = make_filename('field_enhancement_overlay_normalized', wl_idx, pol_idx, plane)
    fpath = os.path.join(out_dir, f'{fname}.png')
    fig.savefig(fpath, dpi=dpi, bbox_inches='tight'); plt.close(fig)
    return fpath


# ============================================================================
# Main
# ============================================================================

def get_max_value(fields, key):
    """field 리스트에서 특정 key의 global max."""
    max_val = 0.0
    for fd in fields:
        if key in fd and fd[key] is not None:
            arr = fd[key]
            valid = arr[np.isfinite(arr)]
            if len(valid) > 0:
                max_val = max(max_val, float(np.max(valid)))
    return max_val


def main():
    parser = argparse.ArgumentParser(description='Normalized field plots for core-shell rods')
    parser.add_argument('--base-dir', type=str,
                        default=os.path.join(Path.home(), 'research/mnpbem/ho_rods'))
    parser.add_argument('--output-name', type=str, default='normalized_fields')
    parser.add_argument('--dpi', type=int, default=300)
    args = parser.parse_args()

    base_dir = args.base_dir
    output_base = os.path.join(base_dir, args.output_name)

    # --- Step 1: Group simulations by core size ---
    pattern = re.compile(r'^(\d+x\d+)_(\d+)$')
    groups = defaultdict(list)

    for name in sorted(os.listdir(base_dir)):
        full_path = os.path.join(base_dir, name)
        if not os.path.isdir(full_path):
            continue
        m = pattern.match(name)
        if m:
            groups[m.group(1)].append(name)

    print(f"Found {len(groups)} core size groups:")
    for core, sims in sorted(groups.items()):
        print(f"  {core}: {len(sims)} simulations")

    # --- Step 2: Load fields & find group-wise global max ---
    group_data = {}
    group_vmax = {}  # {core: {'enhancement': float, 'intensity': float}}

    for core_size, sim_names in sorted(groups.items()):
        print(f"\n[{core_size}] Loading field data...")
        entries = []
        all_fields = []

        for sim_name in sim_names:
            sim_dir = os.path.join(base_dir, sim_name)
            mat_path = os.path.join(sim_dir, 'simulation_results.mat')

            if not os.path.exists(mat_path):
                print(f"  {sim_name}: no results file, skipping")
                continue

            config = load_config_from_snapshot(sim_dir)
            if config is None:
                print(f"  {sim_name}: no config_snapshot, skipping")
                continue

            try:
                fields = load_field_from_mat(mat_path)
            except Exception as e:
                print(f"  {sim_name}: error: {e}")
                continue

            if not fields:
                print(f"  {sim_name}: no field data, skipping")
                continue

            entries.append((sim_name, config, fields))
            all_fields.extend(fields)

            enh_max = get_max_value(fields, 'enhancement')
            print(f"  {sim_name}: {len(fields)} field(s), enh_max = {enh_max:.1f}")

        # Group-wide max values
        vmax = {
            'enhancement': get_max_value(all_fields, 'enhancement'),
            'intensity': get_max_value(all_fields, 'intensity'),
            'enhancement_ext': get_max_value(all_fields, 'enhancement_ext'),
            'enhancement_int': get_max_value(all_fields, 'enhancement_int'),
        }
        # For separate/comparison/overlay: use max of ext, int, merged
        vmax['combined'] = max(vmax['enhancement'], vmax['enhancement_ext'], vmax['enhancement_int'])

        group_data[core_size] = entries
        group_vmax[core_size] = vmax
        print(f"  → Group vmax: enh={vmax['enhancement']:.1f}, "
              f"int={vmax['intensity']:.1f}, ext={vmax['enhancement_ext']:.1f}, "
              f"int_field={vmax['enhancement_int']:.1f}")

    # --- Step 3: Generate all normalized plots ---
    print("\n" + "=" * 60)
    print("Generating normalized plots...")
    print("=" * 60)

    total = 0
    for core_size, entries in sorted(group_data.items()):
        vmax = group_vmax[core_size]
        if vmax['enhancement'] <= 0:
            print(f"\n[{core_size}] no valid enhancement, skipping")
            continue

        print(f"\n[{core_size}] Plotting (enh vmax={vmax['enhancement']:.1f})...")

        for sim_name, config, fields in entries:
            out_dir = os.path.join(output_base, sim_name)
            os.makedirs(out_dir, exist_ok=True)

            for fd in fields:
                # 1. Enhancement (항상)
                if 'enhancement' in fd:
                    f = plot_enhancement(fd, config, vmax['enhancement'], out_dir, sim_name, args.dpi)
                    print(f"  {os.path.basename(f)}")
                    total += 1

                # 2. Intensity (있으면)
                if 'intensity' in fd and vmax['intensity'] > 0:
                    f = plot_intensity(fd, config, vmax['intensity'], out_dir, sim_name, args.dpi)
                    if f:
                        print(f"  {os.path.basename(f)}")
                        total += 1

                # 3. Separate ext/int (있으면)
                if 'enhancement_ext' in fd and 'enhancement_int' in fd:
                    f = plot_separate(fd, config, vmax['combined'], out_dir, sim_name, args.dpi)
                    if f:
                        print(f"  {os.path.basename(f)}")
                        total += 1

                    # 4. Comparison ext/int/merged
                    f = plot_comparison(fd, config, vmax['combined'], out_dir, sim_name, args.dpi)
                    if f:
                        print(f"  {os.path.basename(f)}")
                        total += 1

                    # 5. Overlay
                    f = plot_overlay(fd, config, vmax['combined'], out_dir, sim_name, args.dpi)
                    if f:
                        print(f"  {os.path.basename(f)}")
                        total += 1

    print(f"\nDone! {total} plots saved to: {output_base}")


if __name__ == '__main__':
    main()

