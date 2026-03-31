import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, PowerNorm
from matplotlib.patches import Circle, Rectangle
from .geometry_cross_section import GeometryCrossSection
from .edge_filter import get_sphere_boundaries_from_config, find_edge_artifacts
from .core_shell_separator import CoreShellSeparator

class Visualizer:
    """Handles all visualization tasks."""
    
    def __init__(self, config, verbose=False):
        self.config = config
        self.verbose = verbose
        self.output_dir = os.path.join(config.get('output_dir'), config.get('simulation_name'))
        self.save_plots = config.get('save_plots', True)
        self.plot_format = config.get('plot_format', ['png', 'pdf'])
        self.dpi = config.get('plot_dpi', 300)
        self.polarizations = config.get('polarizations', [])
        self.propagation_dirs = config.get('propagation_dirs', [])
        self.geometry = GeometryCrossSection(config, verbose)
    
    def _format_vector_label(self, vec):
        """Format vector as compact string."""
        if vec is None or len(vec) == 0:
            return ""
        vec_rounded = np.round(vec, 3)
        return f"[{vec_rounded[0]:.0f} {vec_rounded[1]:.0f} {vec_rounded[2]:.0f}]"

    def _get_polarization_label(self, ipol):
        """Get descriptive label for polarization."""
        if ipol < len(self.polarizations) and ipol < len(self.propagation_dirs):
            pol_vec = self.polarizations[ipol]
            prop_vec = self.propagation_dirs[ipol]
            pol_str = self._format_vector_label(pol_vec)
            prop_str = self._format_vector_label(prop_vec)
            return f"Pol{pol_str} Prop{prop_str}"
        else:
            return f"Polarization {ipol+1}"
    
    def create_all_plots(self, data, analysis_results=None):
        """Create all visualization plots."""
        plots_created = []

        # Spectrum plots (skip if no cross section data)
        has_spectrum_data = (
            'wavelength' in data and
            'extinction' in data and
            data['extinction'] is not None and
            data['extinction'].size > 0
        )
        if has_spectrum_data:
            spectrum_file = self.plot_spectrum(data)
            plots_created.append(spectrum_file)

        # Polarization comparison
        if has_spectrum_data and data['extinction'].shape[1] > 1:
            pol_file = self.plot_polarization_comparison(data)
            plots_created.append(pol_file)

        # Unpolarized spectrum plots (if available)
        if analysis_results and 'unpolarized_spectrum' in analysis_results:
            unpol_files = self.plot_unpolarized_spectrum(data, analysis_results)
            plots_created.extend(unpol_files)

        # Field plots
        if 'fields' in data:
            field_files = self.plot_fields(data)
            plots_created.extend(field_files)

            # Unpolarized field plots (if conditions met)
            if analysis_results and analysis_results.get('unpolarized', {}).get('can_calculate', False):
                unpol_field_files = self.plot_unpolarized_fields(data, analysis_results)
                plots_created.extend(unpol_field_files)

        # Surface charge plots
        if 'surface_charge' in data and data['surface_charge']:
            if self.verbose:
                print("\n  Creating surface charge plots...")
            sc_files = self.plot_surface_charge(data)
            plots_created.extend(sc_files)

            # Surface charge phase analysis (Re/Im/Amplitude/Phase)
            if self.verbose:
                print("\n  Creating surface charge phase analysis plots...")
            phase_files = self.plot_surface_charge_phase_analysis(data)
            plots_created.extend(phase_files)

        return plots_created
    
    def plot_spectrum(self, data):
        """Plot extinction, scattering, and absorption spectra for each polarization."""
        wavelength = data['wavelength']
        extinction = data['extinction']
        scattering = data['scattering']
        absorption = data['absorption']
        
        # Check x-axis unit preference
        xaxis_unit = self.config.get('spectrum_xaxis', 'wavelength')
        
        # Convert to energy if requested
        if xaxis_unit == 'energy':
            # E(eV) = 1239.84 / λ(nm)
            xdata = 1239.84 / wavelength
            xlabel_text = 'Energy (eV)'
            # Reverse order for energy (high energy = short wavelength)
            xdata = xdata[::-1]
            extinction = extinction[::-1, :]
            scattering = scattering[::-1, :]
            absorption = absorption[::-1, :]
        else:
            xdata = wavelength
            xlabel_text = 'Wavelength (nm)'
        
        n_pol = extinction.shape[1]
        saved_files_all = []
        
        # Create separate plot for each polarization
        for ipol in range(n_pol):
            fig, ax = plt.subplots(figsize=(10, 6))
            
            ax.plot(xdata, extinction[:, ipol], 'b-', linewidth=2, label='Extinction')
            ax.plot(xdata, scattering[:, ipol], 'r--', linewidth=2, label='Scattering')
            ax.plot(xdata, absorption[:, ipol], 'g:', linewidth=2, label='Absorption')
            
            ax.set_xlabel(xlabel_text, fontsize=12)
            ax.set_ylabel('Cross Section (nm²)', fontsize=12)

            # ✅ FIX: Don't duplicate "Polarization"
            pol_label = self._get_polarization_label(ipol)
            ax.set_title(f'Optical Spectra - {pol_label}', fontsize=14, fontweight='bold')
            ax.legend(fontsize=11)
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            # Save plot with polarization index
            base_filename = f'simulation_spectrum_pol{ipol+1}'
            saved_files = self._save_figure(fig, base_filename)
            if saved_files:
                saved_files_all.extend(saved_files)
            plt.close(fig)
        
        return saved_files_all
    
    def plot_polarization_comparison(self, data):
        """Plot comparison of different polarizations for all cross sections."""
        wavelength = data['wavelength']
        extinction = data['extinction']
        scattering = data['scattering']
        absorption = data['absorption']
        n_pol = extinction.shape[1]
        
        # Check x-axis unit preference
        xaxis_unit = self.config.get('spectrum_xaxis', 'wavelength')
        
        # Convert to energy if requested
        if xaxis_unit == 'energy':
            xdata = 1239.84 / wavelength
            xlabel_text = 'Energy (eV)'
            # Reverse order for energy
            xdata = xdata[::-1]
            extinction = extinction[::-1, :]
            scattering = scattering[::-1, :]
            absorption = absorption[::-1, :]
        else:
            xdata = wavelength
            xlabel_text = 'Wavelength (nm)'
        
        colors = plt.cm.viridis(np.linspace(0, 1, n_pol))
        saved_files_all = []
        
        # ========== Extinction Comparison ==========
        fig, ax = plt.subplots(figsize=(10, 6))
        
        for i in range(n_pol):
            # ✅ FIX: Use polarization label
            pol_label = self._get_polarization_label(i)
            ax.plot(xdata, extinction[:, i], 
                   color=colors[i], linewidth=2, 
                   label=pol_label)
        
        ax.set_xlabel(xlabel_text, fontsize=12)
        ax.set_ylabel('Extinction Cross Section (nm²)', fontsize=12)
        ax.set_title('Polarization Comparison - Extinction', fontsize=14, fontweight='bold')
        ax.legend(fontsize=9)  # Smaller for long labels
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        base_filename = 'simulation_polarization_extinction'
        saved_files = self._save_figure(fig, base_filename)
        if saved_files:
            saved_files_all.extend(saved_files)
        plt.close(fig)
        
        # ========== Scattering Comparison ==========
        fig, ax = plt.subplots(figsize=(10, 6))
        
        for i in range(n_pol):
            pol_label = self._get_polarization_label(i)
            ax.plot(xdata, scattering[:, i], 
                   color=colors[i], linewidth=2, 
                   label=pol_label)
        
        ax.set_xlabel(xlabel_text, fontsize=12)
        ax.set_ylabel('Scattering Cross Section (nm²)', fontsize=12)
        ax.set_title('Polarization Comparison - Scattering', fontsize=14, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        base_filename = 'simulation_polarization_scattering'
        saved_files = self._save_figure(fig, base_filename)
        if saved_files:
            saved_files_all.extend(saved_files)
        plt.close(fig)
        
        # ========== Absorption Comparison ==========
        fig, ax = plt.subplots(figsize=(10, 6))
        
        for i in range(n_pol):
            pol_label = self._get_polarization_label(i)
            ax.plot(xdata, absorption[:, i], 
                   color=colors[i], linewidth=2, 
                   label=pol_label)
        
        ax.set_xlabel(xlabel_text, fontsize=12)
        ax.set_ylabel('Absorption Cross Section (nm²)', fontsize=12)
        ax.set_title('Polarization Comparison - Absorption', fontsize=14, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        base_filename = 'simulation_polarization_absorption'
        saved_files = self._save_figure(fig, base_filename)
        if saved_files:
            saved_files_all.extend(saved_files)
        plt.close(fig)
        
        return saved_files_all
    
    def plot_fields(self, data):
        """Plot electromagnetic field distributions."""
        if 'fields' not in data or not data['fields']:
            return []

        fields = data['fields']
        saved_files = []

        # Plot for each field entry (may have multiple wavelengths and polarizations)
        for idx, field_data in enumerate(fields):
            # Get polarization and wavelength indices from field_data
            # Fall back to enumerate index for backwards compatibility
            pol_idx = field_data.get('polarization_idx', idx)
            wl_idx = field_data.get('wavelength_idx')
            wavelength = field_data.get('wavelength')

            # Enhancement plot
            enhancement_file = self._plot_field_enhancement(field_data, pol_idx, wl_idx)
            if enhancement_file:
                saved_files.extend(enhancement_file)

            # Intensity plot (skip if no intensity data)
            if 'intensity' in field_data and field_data['intensity'] is not None:
                intensity_file = self._plot_field_intensity(field_data, pol_idx, wl_idx)
                if intensity_file:
                    saved_files.extend(intensity_file)

            # Vector field plot (optional, for 2D slices)
            if self._is_2d_slice(field_data):
                vector_file = self._plot_field_vectors(field_data, pol_idx, wl_idx)
                if vector_file:
                    saved_files.extend(vector_file)

        if self.verbose:
            print("\n  Creating separate internal/external field plots...")
        
        separate_files = self.plot_field_separate_internal_external(fields)
        if separate_files:
            saved_files.extend(separate_files)
            if self.verbose:
                print(f"  Created {len(separate_files)} separate field plot(s)")

        return saved_files
    
    def _plot_field_enhancement(self, field_data, polarization_idx, wavelength_idx=None):
        """Plot intensity enhancement |E|²/|E0|²."""
        enhancement = field_data['enhancement']
        x_grid = field_data['x_grid']
        y_grid = field_data['y_grid']
        z_grid = field_data['z_grid']
        wavelength = field_data['wavelength']

        # FIX: Handle scalar enhancement
        if not isinstance(enhancement, np.ndarray):
            enhancement = np.array([[enhancement]])
        elif enhancement.ndim == 0:
            enhancement = np.array([[enhancement.item()]])
        elif enhancement.ndim == 1:
            enhancement = enhancement.reshape(1, -1)

        # FIX: Convert complex to real magnitude for plotting
        if np.iscomplexobj(enhancement):
            enhancement = np.abs(enhancement)

        # FIX: Transpose if shape is (nx, ny) instead of expected (ny, nx)
        n_unique_x = len(np.unique(x_grid))
        n_unique_y = len(np.unique(y_grid))
        if enhancement.shape == (n_unique_x, n_unique_y):
            enhancement = enhancement.T

        # Determine plane type
        plane_type, extent, x_label, y_label = self._determine_plane(x_grid, y_grid, z_grid)

        # FIX: Use polarization label
        pol_label = self._get_polarization_label(polarization_idx)

        # FIX: Use masked array to make NaN transparent (instead of black)
        enhancement_masked = np.ma.masked_invalid(enhancement)

        # Create figure
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # Calculate percentile-based limits for better visualization
        valid_data = enhancement_masked.compressed()  # Get non-masked values
        if len(valid_data) > 0:
            vmin_linear = np.percentile(valid_data, 1)
            vmax_linear = np.percentile(valid_data, 99)
        else:
            vmin_linear, vmax_linear = 0, 1

        # Linear scale with percentile clipping
        im1 = ax1.imshow(enhancement_masked, extent=extent, origin='lower',
                        cmap='hot', aspect='auto', vmin=vmin_linear, vmax=vmax_linear)
        ax1.set_xlabel(x_label, fontsize=11)
        ax1.set_ylabel(y_label, fontsize=11)
        ax1.set_title(f'Intensity Enhancement (Linear)\nλ = {wavelength:.1f} nm, {pol_label}',
                     fontsize=11, fontweight='bold')
        cbar1 = plt.colorbar(im1, ax=ax1)
        cbar1.set_label('|E|²/|E₀|²', fontsize=11)

        z_plane = float(z_grid.flat[0])  # Extract z-coordinate
        sections = self.geometry.get_cross_section(z_plane)
        for section in sections:
            self._draw_material_boundary(ax1, section, plane_type)

        # Log scale
        if len(valid_data) > 0 and np.any(valid_data > 0):
            # Use percentile for log scale limits
            positive_data = valid_data[valid_data > 0]
            vmin_log = max(np.percentile(positive_data, 5), 0.1)  # At least 0.1
            vmax_log = np.percentile(positive_data, 99.5)

            if vmin_log >= vmax_log:
                vmin_log = vmax_log / 100

            im2 = ax2.imshow(enhancement_masked, extent=extent, origin='lower',
                            cmap='hot', aspect='auto',
                            norm=LogNorm(vmin=vmin_log, vmax=vmax_log))
            ax2.set_xlabel(x_label, fontsize=11)
            ax2.set_ylabel(y_label, fontsize=11)
            ax2.set_title(f'Intensity Enhancement (Log Scale)\nλ = {wavelength:.1f} nm, {pol_label}',
                         fontsize=11, fontweight='bold')
            cbar2 = plt.colorbar(im2, ax=ax2)
            for section in sections:
                self._draw_material_boundary(ax2, section, plane_type)
            cbar2.set_label('|E|²/|E₀|²', fontsize=11)
        else:
            im2 = ax2.imshow(enhancement_masked, extent=extent, origin='lower',
                            cmap='hot', aspect='auto')
            ax2.set_xlabel(x_label, fontsize=11)
            ax2.set_ylabel(y_label, fontsize=11)
            ax2.set_title(f'Intensity Enhancement\nλ = {wavelength:.1f} nm, {pol_label}',
                         fontsize=11, fontweight='bold')
            cbar2 = plt.colorbar(im2, ax=ax2)
            for section in sections:
                self._draw_material_boundary(ax2, section, plane_type)
            cbar2.set_label('|E|²/|E₀|²', fontsize=11)

        plt.tight_layout()

        # Save - include wavelength info if multiple wavelengths
        if wavelength_idx is not None:
            base_filename = f'field_enhancement_wl{wavelength_idx}_pol{polarization_idx+1}_{plane_type}'
        else:
            base_filename = f'field_enhancement_pol{polarization_idx+1}_{plane_type}'
        saved_files = self._save_figure(fig, base_filename)
        plt.close(fig)

        return saved_files

    def _plot_field_intensity(self, field_data, polarization_idx, wavelength_idx=None):
        """Plot field intensity |E|²."""
        intensity = field_data['intensity']
        x_grid = field_data['x_grid']
        y_grid = field_data['y_grid']
        z_grid = field_data['z_grid']
        wavelength = field_data['wavelength']

        # FIX: Handle scalar intensity
        if not isinstance(intensity, np.ndarray):
            intensity = np.array([[intensity]])
        elif intensity.ndim == 0:
            intensity = np.array([[intensity.item()]])
        elif intensity.ndim == 1:
            intensity = intensity.reshape(1, -1)

        # FIX: Convert complex to real magnitude for plotting
        if np.iscomplexobj(intensity):
            intensity = np.abs(intensity)

        # FIX: Transpose if shape is (nx, ny) instead of expected (ny, nx)
        n_unique_x = len(np.unique(x_grid))
        n_unique_y = len(np.unique(y_grid))
        if intensity.shape == (n_unique_x, n_unique_y):
            intensity = intensity.T

        # Determine plane type
        plane_type, extent, x_label, y_label = self._determine_plane(x_grid, y_grid, z_grid)

        # FIX: Use polarization label
        pol_label = self._get_polarization_label(polarization_idx)

        # FIX: Use masked array to make NaN transparent
        intensity_masked = np.ma.masked_invalid(intensity)

        # Create figure
        fig, ax = plt.subplots(figsize=(9, 7))

        # Use percentile-based scaling for better visualization of hotspots
        valid_data = intensity_masked.compressed()
        if len(valid_data) > 0 and np.any(valid_data > 0):
            positive_data = valid_data[valid_data > 0]
            if len(positive_data) > 0:
                # Use percentile to avoid extreme outliers dominating colorscale
                vmin_log = max(np.percentile(positive_data, 2), 1e-10)
                vmax_log = np.percentile(positive_data, 99.5)

                if vmin_log >= vmax_log:
                    vmin_log = vmax_log / 1000

                im = ax.imshow(intensity_masked, extent=extent, origin='lower',
                              cmap='inferno', aspect='auto',
                              norm=LogNorm(vmin=vmin_log, vmax=vmax_log))
            else:
                im = ax.imshow(intensity_masked, extent=extent, origin='lower',
                              cmap='inferno', aspect='auto')
        else:
            im = ax.imshow(intensity_masked, extent=extent, origin='lower',
                          cmap='inferno', aspect='auto')

        ax.set_xlabel(x_label, fontsize=11)
        ax.set_ylabel(y_label, fontsize=11)
        ax.set_title(f'Field Intensity |E|² (Log Scale)\nλ = {wavelength:.1f} nm, {pol_label}',
                    fontsize=12, fontweight='bold')

        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('|E|² (a.u.)', fontsize=11)

        z_plane = float(z_grid.flat[0])
        sections = self.geometry.get_cross_section(z_plane)
        for section in sections:
            self._draw_material_boundary(ax, section, plane_type)
        
        plt.tight_layout()

        # Save - include wavelength info if multiple wavelengths
        if wavelength_idx is not None:
            base_filename = f'field_intensity_wl{wavelength_idx}_pol{polarization_idx+1}_{plane_type}'
        else:
            base_filename = f'field_intensity_pol{polarization_idx+1}_{plane_type}'
        saved_files = self._save_figure(fig, base_filename)
        plt.close(fig)

        return saved_files

    def _plot_field_vectors(self, field_data, polarization_idx, wavelength_idx=None):
        """Plot electric field vector arrows (for 2D slices)."""
        e_total = field_data.get('e_total')
        if e_total is None:
            return []

        # FIX: Skip vector plot if e_total doesn't have expected 3D shape for vector components
        # e_total should be (rows, cols, 3) for x, y, z components
        if not isinstance(e_total, np.ndarray):
            return []
        if e_total.ndim < 3:
            # e_total is 2D or less - cannot extract vector components
            return []
        if e_total.shape[-1] < 3:
            # Last dimension should have at least 3 components (x, y, z)
            return []

        x_grid = field_data['x_grid']
        y_grid = field_data['y_grid']
        z_grid = field_data['z_grid']
        wavelength = field_data['wavelength']
        enhancement = field_data['enhancement']

        # Ensure grids are numpy arrays
        if not isinstance(x_grid, np.ndarray):
            x_grid = np.array([[x_grid]])
        if not isinstance(y_grid, np.ndarray):
            y_grid = np.array([[y_grid]])
        if not isinstance(z_grid, np.ndarray):
            z_grid = np.array([[z_grid]])

        # Handle 0D arrays
        if x_grid.ndim == 0:
            x_grid = np.array([[x_grid.item()]])
        if y_grid.ndim == 0:
            y_grid = np.array([[y_grid.item()]])
        if z_grid.ndim == 0:
            z_grid = np.array([[z_grid.item()]])

        # Handle 1D arrays - reshape to 2D
        if x_grid.ndim == 1:
            x_grid = x_grid.reshape(1, -1)
        if y_grid.ndim == 1:
            y_grid = y_grid.reshape(1, -1)
        if z_grid.ndim == 1:
            z_grid = z_grid.reshape(1, -1)

        # Determine plane and extract relevant components
        plane_type, extent, x_label, y_label = self._determine_plane(x_grid, y_grid, z_grid)

        # FIX: Use polarization label
        pol_label = self._get_polarization_label(polarization_idx)

        # FIX: Convert complex enhancement to real magnitude for plotting
        if np.iscomplexobj(enhancement):
            enhancement = np.abs(enhancement)

        # Properly extract coordinates and field components
        if plane_type == 'xz':
            x_coord = x_grid[0, :]
            z_coord = z_grid[:, 0]
            e_x = e_total[:, :, 0].real
            e_z = e_total[:, :, 2].real
            x_plot = x_coord
            y_plot = z_coord
            U = e_x
            V = e_z
            
        elif plane_type == 'xy':
            x_coord = x_grid[0, :]
            y_coord = y_grid[:, 0]
            e_x = e_total[:, :, 0].real
            e_y = e_total[:, :, 1].real
            x_plot = x_coord
            y_plot = y_coord
            U = e_x
            V = e_y
            
        elif plane_type == 'yz':
            y_coord = y_grid[:, 0]
            z_coord = z_grid[0, :]
            e_y = e_total[:, :, 1].real
            e_z = e_total[:, :, 2].real
            x_plot = y_coord
            y_plot = z_coord
            U = e_y
            V = e_z
            
        else:
            return []
        
        # Downsample for vector plot
        nx, ny = U.shape
        skip_x = max(1, nx // 15)
        skip_y = max(1, ny // 15)
        
        x_down = x_plot[::skip_y]
        y_down = y_plot[::skip_x]
        
        X, Y = np.meshgrid(x_down, y_down)
        
        U_down = U[::skip_x, ::skip_y]
        V_down = V[::skip_x, ::skip_y]
        
        magnitude = np.sqrt(U_down**2 + V_down**2)
        magnitude_max = np.max(magnitude)
        
        if magnitude_max > 1e-10:
            U_norm = U_down / (magnitude + 1e-10)
            V_norm = V_down / (magnitude + 1e-10)
        else:
            U_norm = U_down
            V_norm = V_down
        
        # Create figure
        fig, ax = plt.subplots(figsize=(10, 8))

        # FIX: Use masked array for NaN transparency
        enhancement_masked = np.ma.masked_invalid(enhancement)

        im = ax.imshow(enhancement_masked, extent=extent, origin='lower',
                      cmap='hot', aspect='auto', alpha=0.7)
        
        q = ax.quiver(X, Y, U_norm, V_norm, magnitude,
                      cmap='cool', scale=25, width=0.004, 
                      alpha=0.9, pivot='middle')
        
        ax.set_xlabel(x_label, fontsize=11)
        ax.set_ylabel(y_label, fontsize=11)
        ax.set_title(f'Electric Field Vectors\nλ = {wavelength:.1f} nm, {pol_label}', 
                    fontsize=12, fontweight='bold')
        
        cbar1 = plt.colorbar(im, ax=ax, pad=0.12, label='|E|²/|E₀|²')
        cbar2 = plt.colorbar(q, ax=ax, label='Field Magnitude')

        plt.tight_layout()

        # Save - include wavelength info if multiple wavelengths
        if wavelength_idx is not None:
            base_filename = f'field_vectors_wl{wavelength_idx}_pol{polarization_idx+1}_{plane_type}'
        else:
            base_filename = f'field_vectors_pol{polarization_idx+1}_{plane_type}'
        saved_files = self._save_figure(fig, base_filename)
        plt.close(fig)

        return saved_files

    def plot_field_separate_internal_external(self, field_data):
        """
        Plot internal and external fields separately if available.

        Creates 3 types of plots:
        1. Separate 2-panel plots (Ext | Int)
        2. Comparison 3-panel plots (Ext | Int | Merged)
        3. Overlay plots (Ext heatmap + Int scatter)

        Only creates plots if field_data contains enhancement_ext and enhancement_int.
        Internal field data is filtered using hybrid edge artifact filter
        to remove BEM boundary artifacts while preserving physical features.
        """
        if not field_data:
            return []

        saved_files = []

        # Get sphere boundaries for edge artifact filter (once for all entries)
        spheres = get_sphere_boundaries_from_config(self.config)
        if spheres and self.verbose:
            print(f"  Edge artifact filter: {len(spheres)} sphere(s) detected")

        # Check if we have separate internal/external data
        for idx, field in enumerate(field_data):
            # Check if this field has separate ext/int data
            has_separate = (
                'enhancement_ext' in field and
                'enhancement_int' in field and
                field['enhancement_ext'] is not None and
                field['enhancement_int'] is not None
            )

            if not has_separate:
                continue  # Skip this field

            pol_idx = field.get('polarization_idx', idx)
            wl_idx = field.get('wavelength_idx')

            if self.verbose:
                print(f"  Creating separate int/ext plots for pol {pol_idx+1}...")

            # Compute artifact mask for internal field (once per field entry)
            artifact_mask = self._compute_artifact_mask(field, spheres)

            # Create separate plots
            sep_files = self._plot_field_separate(field, pol_idx, wl_idx, artifact_mask)
            if sep_files:
                saved_files.extend(sep_files)

            # Create comparison plots
            comp_files = self._plot_field_comparison(field, pol_idx, wl_idx, artifact_mask)
            if comp_files:
                saved_files.extend(comp_files)

            # Create overlay plots
            overlay_files = self._plot_field_overlay(field, pol_idx, wl_idx, artifact_mask)
            if overlay_files:
                saved_files.extend(overlay_files)

        return saved_files

    def _compute_artifact_mask(self, field, spheres):
        """
        Compute artifact mask for internal field data using hybrid edge filter.

        Returns boolean mask (True = artifact pixel to remove), or None if
        filtering is not possible.
        """
        if spheres is None or len(spheres) == 0:
            return None

        # Use enhancement_int as detection source
        detection_key = None
        for candidate in ['enhancement_int', 'intensity_int', 'e_sq_int']:
            if candidate in field and field[candidate] is not None:
                detection_key = candidate
                break

        if detection_key is None:
            return None

        det_data = np.array(field[detection_key], dtype=float)
        if np.iscomplexobj(det_data):
            det_data = np.abs(det_data)

        x_grid = np.atleast_2d(np.asarray(field['x_grid'], dtype=float))
        y_grid = np.atleast_2d(np.asarray(field['y_grid'], dtype=float))
        z_grid = np.atleast_2d(np.asarray(field['z_grid'], dtype=float))

        # Ensure grids match data shape
        if x_grid.shape != det_data.shape and x_grid.size == det_data.size:
            x_grid = x_grid.reshape(det_data.shape)
            y_grid = y_grid.reshape(det_data.shape)
            z_grid = z_grid.reshape(det_data.shape)

        int_mask = ~np.isnan(det_data) & np.isfinite(det_data)

        artifact_mask, n_artifacts = find_edge_artifacts(
            det_data, x_grid, y_grid, z_grid, spheres,
            mask=int_mask,
            edge_threshold=1.0,
            isolation_ratio=1.3,
            verbose=self.verbose
        )

        if self.verbose and n_artifacts > 0:
            print(f"    Edge filter: {n_artifacts} artifact pixels will be removed "
                  f"from internal + merged plots (detected from {detection_key})")

        return artifact_mask
    
    def _plot_field_separate(self, field_data, polarization_idx, wavelength_idx=None, artifact_mask=None):
        """Plot internal and external fields separately (2 subplots)."""
        saved_files = []

        # Extract data
        enhancement_ext = np.array(field_data['enhancement_ext'])
        enhancement_int = np.array(field_data['enhancement_int'])
        x_grid = field_data['x_grid']
        y_grid = field_data['y_grid']
        z_grid = field_data['z_grid']
        wavelength = field_data['wavelength']

        # Convert complex to magnitude
        if np.iscomplexobj(enhancement_ext):
            enhancement_ext = np.abs(enhancement_ext)
        if np.iscomplexobj(enhancement_int):
            enhancement_int = np.abs(enhancement_int)

        # Apply edge artifact filter to internal field
        if artifact_mask is not None and artifact_mask.shape == enhancement_int.shape:
            enhancement_int = enhancement_int.copy()
            enhancement_int[artifact_mask] = np.nan
        
        # Determine plane
        plane_type, extent, x_label, y_label = self._determine_plane(x_grid, y_grid, z_grid)
        pol_label = self._get_polarization_label(polarization_idx)
        
        # Masked arrays for NaN transparency
        enh_ext_masked = np.ma.masked_invalid(enhancement_ext)
        enh_int_masked = np.ma.masked_invalid(enhancement_int)
        
        # Determine color scale (use same for both)
        valid_ext = enh_ext_masked.compressed()
        valid_int = enh_int_masked.compressed()
        
        if len(valid_ext) > 0 and len(valid_int) > 0:
            vmin = min(np.percentile(valid_ext, 1), np.percentile(valid_int, 1))
            vmax = max(np.percentile(valid_ext, 99), np.percentile(valid_int, 99))
        elif len(valid_ext) > 0:
            vmin = np.percentile(valid_ext, 1)
            vmax = np.percentile(valid_ext, 99)
        elif len(valid_int) > 0:
            vmin = np.percentile(valid_int, 1)
            vmax = np.percentile(valid_int, 99)
        else:
            vmin, vmax = 0, 1
        
        # Create figure
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Plot 1: External field
        im1 = axes[0].imshow(enh_ext_masked, extent=extent, origin='lower',
                            cmap='hot', aspect='auto', vmin=vmin, vmax=vmax)
        axes[0].set_xlabel(x_label, fontsize=11)
        axes[0].set_ylabel(y_label, fontsize=11)
        axes[0].set_title(f'External Field Only\nλ = {wavelength:.1f} nm, {pol_label}',
                         fontsize=12, fontweight='bold')
        
        cbar1 = plt.colorbar(im1, ax=axes[0])
        cbar1.set_label('|E|²/|E₀|²', fontsize=11)

        # Add particle boundaries
        z_plane = float(z_grid.flat[0]) if isinstance(z_grid, np.ndarray) else float(z_grid)
        sections = self.geometry.get_cross_section(z_plane)
        for section in sections:
            self._draw_material_boundary(axes[0], section, plane_type)

        # Count valid points
        n_valid_ext = np.sum(np.isfinite(enhancement_ext))
        axes[0].text(0.02, 0.98, f'Valid: {n_valid_ext} pts',
                    transform=axes[0].transAxes, fontsize=9,
                    verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        # Plot 2: Internal field
        im2 = axes[1].imshow(enh_int_masked, extent=extent, origin='lower',
                            cmap='hot', aspect='auto', vmin=vmin, vmax=vmax)
        axes[1].set_xlabel(x_label, fontsize=11)
        axes[1].set_ylabel(y_label, fontsize=11)
        axes[1].set_title(f'Internal Field Only\nλ = {wavelength:.1f} nm, {pol_label}',
                         fontsize=12, fontweight='bold')

        cbar2 = plt.colorbar(im2, ax=axes[1])
        cbar2.set_label('|E|²/|E₀|²', fontsize=11)
        
        for section in sections:
            self._draw_material_boundary(axes[1], section, plane_type)
        
        # Count valid points
        n_valid_int = np.sum(np.isfinite(enhancement_int))
        axes[1].text(0.02, 0.98, f'Valid: {n_valid_int} pts',
                    transform=axes[1].transAxes, fontsize=9,
                    verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        
        # Save
        if wavelength_idx is not None:
            base_filename = f'field_enhancement_separate_wl{wavelength_idx}_pol{polarization_idx+1}_{plane_type}'
        else:
            base_filename = f'field_enhancement_separate_pol{polarization_idx+1}_{plane_type}'
        
        files = self._save_figure(fig, base_filename)
        if files:
            saved_files.extend(files)
        plt.close(fig)
        
        return saved_files
    
    def _plot_field_comparison(self, field_data, polarization_idx, wavelength_idx=None, artifact_mask=None):
        """Plot 3-panel comparison: External | Internal | Merged."""
        saved_files = []

        # Extract data
        enhancement_ext = np.array(field_data['enhancement_ext'])
        enhancement_int = np.array(field_data['enhancement_int'])
        enhancement_merged = np.array(field_data['enhancement'])
        x_grid = field_data['x_grid']
        y_grid = field_data['y_grid']
        z_grid = field_data['z_grid']
        wavelength = field_data['wavelength']

        # Convert complex to magnitude
        if np.iscomplexobj(enhancement_ext):
            enhancement_ext = np.abs(enhancement_ext)
        if np.iscomplexobj(enhancement_int):
            enhancement_int = np.abs(enhancement_int)
        if np.iscomplexobj(enhancement_merged):
            enhancement_merged = np.abs(enhancement_merged)

        # Apply edge artifact filter to internal and merged fields
        if artifact_mask is not None:
            if artifact_mask.shape == enhancement_int.shape:
                enhancement_int = enhancement_int.copy()
                enhancement_int[artifact_mask] = np.nan
            if artifact_mask.shape == enhancement_merged.shape:
                enhancement_merged = enhancement_merged.copy()
                enhancement_merged[artifact_mask] = np.nan
        
        # Determine plane
        plane_type, extent, x_label, y_label = self._determine_plane(x_grid, y_grid, z_grid)
        pol_label = self._get_polarization_label(polarization_idx)
        
        # Masked arrays
        enh_ext_masked = np.ma.masked_invalid(enhancement_ext)
        enh_int_masked = np.ma.masked_invalid(enhancement_int)
        enh_merged_masked = np.ma.masked_invalid(enhancement_merged)
        
        # Determine color scale (use same for all 3)
        valid_data = []
        for enh in [enh_ext_masked, enh_int_masked, enh_merged_masked]:
            compressed = enh.compressed()
            if len(compressed) > 0:
                valid_data.extend(compressed)
        
        if len(valid_data) > 0:
            vmin = np.percentile(valid_data, 1)
            vmax = np.percentile(valid_data, 99)
        else:
            vmin, vmax = 0, 1
        
        # Create figure
        fig, axes = plt.subplots(1, 3, figsize=(22, 6))
        
        titles = ['External Field Only', 'Internal Field Only', 'Merged (Combined)']
        enhancements = [enh_ext_masked, enh_int_masked, enh_merged_masked]
        
        z_plane = float(z_grid.flat[0]) if isinstance(z_grid, np.ndarray) else float(z_grid)
        sections = self.geometry.get_cross_section(z_plane)
        
        for idx, (ax, title, enh) in enumerate(zip(axes, titles, enhancements)):
            im = ax.imshow(enh, extent=extent, origin='lower',
                          cmap='hot', aspect='auto', vmin=vmin, vmax=vmax)
            
            ax.set_xlabel(x_label, fontsize=11)
            ax.set_ylabel(y_label, fontsize=11)
            ax.set_title(f'{title}\nλ = {wavelength:.1f} nm, {pol_label}',
                        fontsize=11, fontweight='bold')
            
            cbar = plt.colorbar(im, ax=ax)
            cbar.set_label('|E|²/|E₀|²', fontsize=10)

            for section in sections:
                self._draw_material_boundary(ax, section, plane_type)

            # Count valid points
            n_valid = np.sum(np.isfinite(enh))
            ax.text(0.02, 0.98, f'Valid: {n_valid} pts',
                   transform=ax.transAxes, fontsize=9,
                   verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        
        # Save
        if wavelength_idx is not None:
            base_filename = f'field_enhancement_comparison_wl{wavelength_idx}_pol{polarization_idx+1}_{plane_type}'
        else:
            base_filename = f'field_enhancement_comparison_pol{polarization_idx+1}_{plane_type}'
        
        files = self._save_figure(fig, base_filename)
        if files:
            saved_files.extend(files)
        plt.close(fig)
        
        return saved_files
    
    def _plot_field_overlay(self, field_data, polarization_idx, wavelength_idx=None, artifact_mask=None):
        """Plot internal field as scatter points over external field heatmap."""
        saved_files = []

        # Extract data
        enhancement_ext = np.array(field_data['enhancement_ext'])
        enhancement_int = np.array(field_data['enhancement_int'])
        x_grid = field_data['x_grid']
        y_grid = field_data['y_grid']
        z_grid = field_data['z_grid']
        wavelength = field_data['wavelength']

        # Convert complex to magnitude
        if np.iscomplexobj(enhancement_ext):
            enhancement_ext = np.abs(enhancement_ext)
        if np.iscomplexobj(enhancement_int):
            enhancement_int = np.abs(enhancement_int)

        # Apply edge artifact filter to internal field
        if artifact_mask is not None and artifact_mask.shape == enhancement_int.shape:
            enhancement_int = enhancement_int.copy()
            enhancement_int[artifact_mask] = np.nan
        
        # Determine plane
        plane_type, extent, x_label, y_label = self._determine_plane(x_grid, y_grid, z_grid)
        pol_label = self._get_polarization_label(polarization_idx)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 9))
        
        # Plot external field as heatmap
        enh_ext_masked = np.ma.masked_invalid(enhancement_ext)
        valid_ext = enh_ext_masked.compressed()
        
        if len(valid_ext) > 0:
            vmin_ext = np.percentile(valid_ext, 1)
            vmax_ext = np.percentile(valid_ext, 99)
        else:
            vmin_ext, vmax_ext = 0, 1
        
        im_ext = ax.imshow(enh_ext_masked, extent=extent, origin='lower',
                          cmap='hot', aspect='auto', 
                          vmin=vmin_ext, vmax=vmax_ext, alpha=0.7)
        
        # Get internal field points (where not NaN)
        mask_int = np.isfinite(enhancement_int) & (enhancement_int > 0)
        
        if np.any(mask_int):
            # Get coordinates of internal points
            if plane_type == 'xy':
                x_int = x_grid[mask_int]
                y_int = y_grid[mask_int]
            elif plane_type == 'xz':
                x_int = x_grid[mask_int]
                y_int = z_grid[mask_int]
            elif plane_type == 'yz':
                x_int = y_grid[mask_int]
                y_int = z_grid[mask_int]
            else:
                x_int = x_grid[mask_int]
                y_int = y_grid[mask_int]
            
            values_int = enhancement_int[mask_int]
            
            # Plot internal field as scatter
            vmin_int = np.min(values_int)
            vmax_int = np.max(values_int)
            
            scatter = ax.scatter(x_int, y_int, c=values_int,
                               cmap='viridis', s=20, 
                               vmin=vmin_int, vmax=vmax_int,
                               edgecolors='black', linewidth=0.3, alpha=0.9,
                               label=f'Internal ({len(x_int)} pts)')
            
            # Add colorbar for internal field
            cbar_int = plt.colorbar(scatter, ax=ax, pad=0.12)
            cbar_int.set_label('|E|²/|E₀|² (Internal)', fontsize=11)

        # Add colorbar for external field
        cbar_ext = plt.colorbar(im_ext, ax=ax)
        cbar_ext.set_label('|E|²/|E₀|² (External)', fontsize=11)
        
        # Add particle boundaries
        z_plane = float(z_grid.flat[0]) if isinstance(z_grid, np.ndarray) else float(z_grid)
        sections = self.geometry.get_cross_section(z_plane)
        for section in sections:
            self._draw_material_boundary(ax, section, plane_type)
        
        ax.set_xlabel(x_label, fontsize=11)
        ax.set_ylabel(y_label, fontsize=11)
        ax.set_title(f'Internal (scatter) + External (heatmap) Fields\nλ = {wavelength:.1f} nm, {pol_label}',
                    fontsize=12, fontweight='bold')
        
        if np.any(mask_int):
            ax.legend(loc='upper right', fontsize=10)
        
        plt.tight_layout()
        
        # Save
        if wavelength_idx is not None:
            base_filename = f'field_enhancement_overlay_wl{wavelength_idx}_pol{polarization_idx+1}_{plane_type}'
        else:
            base_filename = f'field_enhancement_overlay_pol{polarization_idx+1}_{plane_type}'
        
        files = self._save_figure(fig, base_filename)
        if files:
            saved_files.extend(files)
        plt.close(fig)
        
        return saved_files

    def _determine_plane(self, x_grid, y_grid, z_grid):
        """Determine which 2D plane is being plotted."""
        # Ensure all grids are numpy arrays
        if not isinstance(x_grid, np.ndarray):
            x_grid = np.array([[x_grid]])
        if not isinstance(y_grid, np.ndarray):
            y_grid = np.array([[y_grid]])
        if not isinstance(z_grid, np.ndarray):
            z_grid = np.array([[z_grid]])

        # Handle 0D arrays
        if x_grid.ndim == 0:
            x_grid = np.array([[x_grid.item()]])
        if y_grid.ndim == 0:
            y_grid = np.array([[y_grid.item()]])
        if z_grid.ndim == 0:
            z_grid = np.array([[z_grid.item()]])

        # Handle 1D arrays
        if x_grid.ndim == 1:
            x_grid = x_grid.reshape(1, -1)
        if y_grid.ndim == 1:
            y_grid = y_grid.reshape(1, -1)
        if z_grid.ndim == 1:
            z_grid = z_grid.reshape(1, -1)
        
        x_constant = len(np.unique(x_grid)) == 1
        y_constant = len(np.unique(y_grid)) == 1
        z_constant = len(np.unique(z_grid)) == 1
        
        if y_constant:
            plane_type = 'xz'
            x_min, x_max = x_grid.min(), x_grid.max()
            z_min, z_max = z_grid.min(), z_grid.max()
            # ✅ FIX: Extend extent if single point
            if x_min == x_max:
                x_min -= 0.5
                x_max += 0.5
            if z_min == z_max:
                z_min -= 0.5
                z_max += 0.5
            extent = [x_min, x_max, z_min, z_max]
            x_label = 'x (nm)'
            y_label = 'z (nm)'
        elif z_constant:
            plane_type = 'xy'
            x_min, x_max = x_grid.min(), x_grid.max()
            y_min, y_max = y_grid.min(), y_grid.max()
            # ✅ FIX: Extend extent if single point
            if x_min == x_max:
                x_min -= 0.5
                x_max += 0.5
            if y_min == y_max:
                y_min -= 0.5
                y_max += 0.5
            extent = [x_min, x_max, y_min, y_max]
            x_label = 'x (nm)'
            y_label = 'y (nm)'
        elif x_constant:
            plane_type = 'yz'
            y_min, y_max = y_grid.min(), y_grid.max()
            z_min, z_max = z_grid.min(), z_grid.max()
            # ✅ FIX: Extend extent if single point
            if y_min == y_max:
                y_min -= 0.5
                y_max += 0.5
            if z_min == z_max:
                z_min -= 0.5
                z_max += 0.5
            extent = [y_min, y_max, z_min, z_max]
            x_label = 'y (nm)'
            y_label = 'z (nm)'
        else:
            plane_type = '3d'
            x_min, x_max = x_grid.min(), x_grid.max()
            y_min, y_max = y_grid.min(), y_grid.max()
            if x_min == x_max:
                x_min -= 0.5
                x_max += 0.5
            if y_min == y_max:
                y_min -= 0.5
                y_max += 0.5
            extent = [x_min, x_max, y_min, y_max]
            x_label = 'x (nm)'
            y_label = 'y (nm)'
        
        return plane_type, extent, x_label, y_label

    def _is_2d_slice(self, field_data):
        """Check if field data is a 2D slice (for vector plots)."""
        x_grid = field_data['x_grid']
        y_grid = field_data['y_grid']
        z_grid = field_data['z_grid']
        
        # ✅ FIX: Handle scalars
        if not isinstance(x_grid, np.ndarray):
            return False  # Single point, not a slice
        
        if x_grid.ndim == 0:
            return False  # Single point
        
        x_constant = len(np.unique(x_grid)) == 1
        y_constant = len(np.unique(y_grid)) == 1
        z_constant = len(np.unique(z_grid)) == 1
        
        return sum([x_constant, y_constant, z_constant]) == 1
    
    def _save_figure(self, fig, base_filename):
        """Save figure in specified formats."""
        saved_files = []
        
        for fmt in self.plot_format:
            filepath = os.path.join(self.output_dir, f'{base_filename}.{fmt}')
            fig.savefig(filepath, dpi=self.dpi, bbox_inches='tight')
            saved_files.append(filepath)
            
            if self.verbose:
                print(f"  Saved: {filepath}")
        
        return saved_files


    def _draw_material_boundary(self, ax, section, plane_type):
        """
        Draw material boundary on field plot.
        
        Parameters
        ----------
        ax : matplotlib axis
            Axis to draw on
        section : dict
            Cross-section information from GeometryCrossSection
        plane_type : str
            Type of plane ('xy', 'xz', 'yz')
        """
        if section['type'] == 'circle':
            # Draw circle
            center = section['center']
            radius = section['radius']
            
            circle = Circle(
                center,
                radius,
                fill=False,
                edgecolor='gray',
                linestyle='--',
                linewidth=2,
                label=section.get('label', 'Material boundary')
            )
            ax.add_patch(circle)
        
        elif section['type'] == 'rectangle':
            # Draw rectangle
            bounds = section['bounds']  # [x_min, x_max, y_min, y_max]
            x_min, x_max, y_min, y_max = bounds
            
            width = x_max - x_min
            height = y_max - y_min
            
            rectangle = Rectangle(
                (x_min, y_min),
                width,
                height,
                fill=False,
                edgecolor='gray',
                linestyle='--',
                linewidth=2,
                label=section.get('label', 'Material boundary')
            )
            ax.add_patch(rectangle)

    # ========================================================================
    # UNPOLARIZED PLOTS
    # ========================================================================

    def plot_unpolarized_spectrum(self, data, analysis_results):
        """
        Plot unpolarized spectrum (FDTD-style incoherent average).

        Creates:
        1. Standalone unpolarized spectrum plot
        2. Comparison plot: all polarizations + unpolarized
        """
        saved_files = []
        unpol = analysis_results['unpolarized_spectrum']

        wavelength = unpol['wavelength']
        unpol_ext = unpol['extinction']
        unpol_sca = unpol['scattering']
        unpol_abs = unpol['absorption']

        # Check x-axis unit preference
        xaxis_unit = self.config.get('spectrum_xaxis', 'wavelength')

        if xaxis_unit == 'energy':
            xdata = 1239.84 / wavelength
            xlabel_text = 'Energy (eV)'
            # Reverse for energy
            xdata = xdata[::-1]
            unpol_ext = unpol_ext[::-1]
            unpol_sca = unpol_sca[::-1]
            unpol_abs = unpol_abs[::-1]
        else:
            xdata = wavelength
            xlabel_text = 'Wavelength (nm)'

        # ========== 1. Standalone Unpolarized Spectrum ==========
        fig, ax = plt.subplots(figsize=(10, 6))

        ax.plot(xdata, unpol_ext, 'b-', linewidth=2, label='Extinction')
        ax.plot(xdata, unpol_sca, 'r--', linewidth=2, label='Scattering')
        ax.plot(xdata, unpol_abs, 'g:', linewidth=2, label='Absorption')

        ax.set_xlabel(xlabel_text, fontsize=12)
        ax.set_ylabel('Cross Section (nm²)', fontsize=12)
        ax.set_title(f'Unpolarized Spectrum\n(FDTD-style incoherent average, {unpol["n_averaged"]} polarizations)',
                    fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        base_filename = 'simulation_spectrum_unpolarized'
        files = self._save_figure(fig, base_filename)
        if files:
            saved_files.extend(files)
        plt.close(fig)

        # ========== 2. Comparison: All polarizations + Unpolarized ==========
        comparison_files = self._plot_spectrum_comparison_with_unpolarized(data, analysis_results)
        saved_files.extend(comparison_files)

        return saved_files

    def _plot_spectrum_comparison_with_unpolarized(self, data, analysis_results):
        """Plot comparison of all polarizations including unpolarized."""
        saved_files = []

        wavelength = data['wavelength']
        extinction = data['extinction']
        scattering = data['scattering']
        absorption = data['absorption']
        n_pol = extinction.shape[1]

        unpol = analysis_results['unpolarized_spectrum']

        # X-axis
        xaxis_unit = self.config.get('spectrum_xaxis', 'wavelength')
        if xaxis_unit == 'energy':
            xdata = 1239.84 / wavelength
            xlabel_text = 'Energy (eV)'
            xdata = xdata[::-1]
            extinction = extinction[::-1, :]
            scattering = scattering[::-1, :]
            absorption = absorption[::-1, :]
            unpol_ext = unpol['extinction'][::-1]
            unpol_sca = unpol['scattering'][::-1]
            unpol_abs = unpol['absorption'][::-1]
        else:
            xdata = wavelength
            xlabel_text = 'Wavelength (nm)'
            unpol_ext = unpol['extinction']
            unpol_sca = unpol['scattering']
            unpol_abs = unpol['absorption']

        # Colors for polarizations + black for unpolarized
        colors = plt.cm.tab10(np.linspace(0, 0.7, n_pol))

        # ========== Extinction Comparison ==========
        fig, ax = plt.subplots(figsize=(10, 6))

        for i in range(n_pol):
            pol_label = self._get_polarization_label(i)
            ax.plot(xdata, extinction[:, i], color=colors[i], linewidth=1.5,
                   linestyle='--', alpha=0.7, label=pol_label)

        ax.plot(xdata, unpol_ext, 'k-', linewidth=2.5, label='Unpolarized')

        ax.set_xlabel(xlabel_text, fontsize=12)
        ax.set_ylabel('Extinction Cross Section (nm²)', fontsize=12)
        ax.set_title('Extinction: Polarizations vs Unpolarized', fontsize=14, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        files = self._save_figure(fig, 'simulation_comparison_extinction_unpolarized')
        if files:
            saved_files.extend(files)
        plt.close(fig)

        # ========== Scattering Comparison ==========
        fig, ax = plt.subplots(figsize=(10, 6))

        for i in range(n_pol):
            pol_label = self._get_polarization_label(i)
            ax.plot(xdata, scattering[:, i], color=colors[i], linewidth=1.5,
                   linestyle='--', alpha=0.7, label=pol_label)

        ax.plot(xdata, unpol_sca, 'k-', linewidth=2.5, label='Unpolarized')

        ax.set_xlabel(xlabel_text, fontsize=12)
        ax.set_ylabel('Scattering Cross Section (nm²)', fontsize=12)
        ax.set_title('Scattering: Polarizations vs Unpolarized', fontsize=14, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        files = self._save_figure(fig, 'simulation_comparison_scattering_unpolarized')
        if files:
            saved_files.extend(files)
        plt.close(fig)

        # ========== Absorption Comparison ==========
        fig, ax = plt.subplots(figsize=(10, 6))

        for i in range(n_pol):
            pol_label = self._get_polarization_label(i)
            ax.plot(xdata, absorption[:, i], color=colors[i], linewidth=1.5,
                   linestyle='--', alpha=0.7, label=pol_label)

        ax.plot(xdata, unpol_abs, 'k-', linewidth=2.5, label='Unpolarized')

        ax.set_xlabel(xlabel_text, fontsize=12)
        ax.set_ylabel('Absorption Cross Section (nm²)', fontsize=12)
        ax.set_title('Absorption: Polarizations vs Unpolarized', fontsize=14, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        files = self._save_figure(fig, 'simulation_comparison_absorption_unpolarized')
        if files:
            saved_files.extend(files)
        plt.close(fig)

        # ========== All-in-one Comparison (3 subplots) ==========
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        for i in range(n_pol):
            pol_label = self._get_polarization_label(i)
            axes[0].plot(xdata, extinction[:, i], color=colors[i], linewidth=1.5,
                        linestyle='--', alpha=0.7, label=pol_label)
            axes[1].plot(xdata, scattering[:, i], color=colors[i], linewidth=1.5,
                        linestyle='--', alpha=0.7, label=pol_label)
            axes[2].plot(xdata, absorption[:, i], color=colors[i], linewidth=1.5,
                        linestyle='--', alpha=0.7, label=pol_label)

        axes[0].plot(xdata, unpol_ext, 'k-', linewidth=2.5, label='Unpolarized')
        axes[1].plot(xdata, unpol_sca, 'k-', linewidth=2.5, label='Unpolarized')
        axes[2].plot(xdata, unpol_abs, 'k-', linewidth=2.5, label='Unpolarized')

        titles = ['Extinction', 'Scattering', 'Absorption']
        for idx, ax in enumerate(axes):
            ax.set_xlabel(xlabel_text, fontsize=11)
            ax.set_ylabel('Cross Section (nm²)', fontsize=11)
            ax.set_title(titles[idx], fontsize=12, fontweight='bold')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

        plt.suptitle('Polarizations vs Unpolarized Comparison', fontsize=14, fontweight='bold')
        plt.tight_layout()

        files = self._save_figure(fig, 'simulation_comparison_all_unpolarized')
        if files:
            saved_files.extend(files)
        plt.close(fig)

        return saved_files

    def plot_unpolarized_fields(self, data, analysis_results):
        """
        Plot unpolarized field distributions.

        Uses FDTD-style incoherent averaging:
        - Intensity: I_unpol = mean(I_pol1, I_pol2, ...)
        - Enhancement: enh_unpol = sqrt(mean(enh1^2, enh2^2, ...))
        """
        saved_files = []
        fields = data.get('fields', [])

        if not fields:
            return saved_files

        unpol_info = analysis_results.get('unpolarized', {})
        method = unpol_info.get('method', '')

        # Determine expected number of polarizations
        if method == 'orthogonal_2pol_average':
            expected_n_pol = 2
        elif method == 'orthogonal_3dir_average':
            expected_n_pol = 3
        else:
            return saved_files

        # Group fields by wavelength
        fields_by_wavelength = {}
        for field in fields:
            wl = field.get('wavelength', 0)
            wl_key = f"{wl:.1f}"
            if wl_key not in fields_by_wavelength:
                fields_by_wavelength[wl_key] = []
            fields_by_wavelength[wl_key].append(field)

        for wl_key, wl_fields in fields_by_wavelength.items():
            # Check if we have all required polarizations
            if len(wl_fields) != expected_n_pol:
                continue

            # Sort by polarization index
            wl_fields_sorted = sorted(wl_fields, key=lambda f: f.get('polarization_idx', 0))

            # Get reference field for grid info
            ref_field = wl_fields_sorted[0]
            x_grid = np.atleast_1d(np.asarray(ref_field.get('x_grid')))
            y_grid = np.atleast_1d(np.asarray(ref_field.get('y_grid')))
            z_grid = np.atleast_1d(np.asarray(ref_field.get('z_grid')))
            wavelength = ref_field.get('wavelength', 0)

            # Calculate unpolarized (incoherent average)
            # NOTE: MATLAB Universal Reference method stores INTENSITY enhancement (|E|²/|E0|²),
            # not field enhancement (|E|/|E0|). For intensity enhancement, we use arithmetic mean.
            enhancements = []
            intensities = []

            for field in wl_fields_sorted:
                enh = field.get('enhancement')
                inten = field.get('intensity')

                if enh is None:
                    continue

                if np.iscomplexobj(enh):
                    enh = np.abs(enh)
                if inten is not None and np.iscomplexobj(inten):
                    inten = np.abs(inten)

                enhancements.append(enh)
                if inten is not None:
                    intensities.append(inten)

            if len(enhancements) != expected_n_pol:
                continue

            # Incoherent average for intensity enhancement (|E|²/|E0|²)
            # Simply average the intensity enhancements across polarizations
            unpol_enh = np.mean(enhancements, axis=0)
            unpol_intensity = np.mean(intensities, axis=0) if len(intensities) == expected_n_pol else unpol_enh

            # Create unpolarized field dict
            unpol_field = {
                'x_grid': x_grid,
                'y_grid': y_grid,
                'z_grid': z_grid,
                'enhancement': unpol_enh,
                'intensity': unpol_intensity,
                'wavelength': wavelength
            }

            # Plot unpolarized enhancement
            unpol_files = self._plot_unpolarized_field_enhancement(
                unpol_field, wavelength, expected_n_pol
            )
            saved_files.extend(unpol_files)

            # Plot unpolarized intensity
            unpol_intensity_files = self._plot_unpolarized_field_intensity(
                unpol_field, wavelength, expected_n_pol
            )
            saved_files.extend(unpol_intensity_files)

            # Plot field comparison (all polarizations + unpolarized)
            comparison_files = self._plot_field_comparison_with_unpolarized(
                wl_fields_sorted, unpol_field, wavelength
            )
            saved_files.extend(comparison_files)

        return saved_files

    def _plot_unpolarized_field_enhancement(self, unpol_field, wavelength, n_pol):
        """Plot unpolarized field enhancement."""
        saved_files = []

        enhancement = unpol_field['enhancement']
        x_grid = unpol_field['x_grid']
        y_grid = unpol_field['y_grid']
        z_grid = unpol_field['z_grid']

        # Handle scalar/1D arrays
        if not isinstance(enhancement, np.ndarray):
            enhancement = np.array([[enhancement]])
        elif enhancement.ndim == 0:
            enhancement = np.array([[enhancement.item()]])
        elif enhancement.ndim == 1:
            enhancement = enhancement.reshape(1, -1)

        if np.iscomplexobj(enhancement):
            enhancement = np.abs(enhancement)

        # Transpose if needed - MATLAB stores (ny, nx) but may need transpose for correct display
        n_unique_x = len(np.unique(x_grid))
        n_unique_y = len(np.unique(y_grid))
        if enhancement.shape == (n_unique_x, n_unique_y):
            enhancement = enhancement.T

        plane_type, extent, x_label, y_label = self._determine_plane(x_grid, y_grid, z_grid)
        enhancement_masked = np.ma.masked_invalid(enhancement)

        # Create figure
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        valid_data = enhancement_masked.compressed()
        if len(valid_data) > 0:
            vmin_linear = np.percentile(valid_data, 1)
            vmax_linear = np.percentile(valid_data, 99)
        else:
            vmin_linear, vmax_linear = 0, 1

        # Linear scale
        im1 = ax1.imshow(enhancement_masked, extent=extent, origin='lower',
                        cmap='hot', aspect='auto', vmin=vmin_linear, vmax=vmax_linear)
        ax1.set_xlabel(x_label, fontsize=11)
        ax1.set_ylabel(y_label, fontsize=11)
        ax1.set_title(f'Unpolarized Intensity Enhancement (Linear)\n'
                     f'λ = {wavelength:.1f} nm, avg of {n_pol} pols',
                     fontsize=11, fontweight='bold')
        cbar1 = plt.colorbar(im1, ax=ax1)
        cbar1.set_label('|E|²/|E₀|²', fontsize=11)

        z_plane = float(z_grid.flat[0]) if isinstance(z_grid, np.ndarray) else float(z_grid)
        sections = self.geometry.get_cross_section(z_plane)
        for section in sections:
            self._draw_material_boundary(ax1, section, plane_type)

        # Log scale
        if len(valid_data) > 0 and np.any(valid_data > 0):
            positive_data = valid_data[valid_data > 0]
            vmin_log = max(np.percentile(positive_data, 5), 0.1)
            vmax_log = np.percentile(positive_data, 99.5)
            if vmin_log >= vmax_log:
                vmin_log = vmax_log / 100

            im2 = ax2.imshow(enhancement_masked, extent=extent, origin='lower',
                            cmap='hot', aspect='auto',
                            norm=LogNorm(vmin=vmin_log, vmax=vmax_log))
        else:
            im2 = ax2.imshow(enhancement_masked, extent=extent, origin='lower',
                            cmap='hot', aspect='auto')

        ax2.set_xlabel(x_label, fontsize=11)
        ax2.set_ylabel(y_label, fontsize=11)
        ax2.set_title(f'Unpolarized Intensity Enhancement (Log)\n'
                     f'λ = {wavelength:.1f} nm, avg of {n_pol} pols',
                     fontsize=11, fontweight='bold')
        cbar2 = plt.colorbar(im2, ax=ax2)
        cbar2.set_label('|E|²/|E₀|²', fontsize=11)

        for section in sections:
            self._draw_material_boundary(ax2, section, plane_type)

        plt.tight_layout()

        base_filename = f'field_enhancement_unpolarized_{plane_type}'
        files = self._save_figure(fig, base_filename)
        if files:
            saved_files.extend(files)
        plt.close(fig)

        return saved_files

    def _plot_unpolarized_field_intensity(self, unpol_field, wavelength, n_pol):
        """Plot unpolarized field intensity."""
        saved_files = []

        intensity = unpol_field['intensity']
        x_grid = unpol_field['x_grid']
        y_grid = unpol_field['y_grid']
        z_grid = unpol_field['z_grid']

        # Handle scalar/1D arrays
        if not isinstance(intensity, np.ndarray):
            intensity = np.array([[intensity]])
        elif intensity.ndim == 0:
            intensity = np.array([[intensity.item()]])
        elif intensity.ndim == 1:
            intensity = intensity.reshape(1, -1)

        if np.iscomplexobj(intensity):
            intensity = np.abs(intensity)

        # FIX: Transpose if needed - check if shape matches (nx, ny) instead of expected (ny, nx)
        n_unique_x = len(np.unique(x_grid))
        n_unique_y = len(np.unique(y_grid))
        if intensity.shape == (n_unique_x, n_unique_y):
            intensity = intensity.T

        plane_type, extent, x_label, y_label = self._determine_plane(x_grid, y_grid, z_grid)

        # Create figure - single plot with log scale
        fig, ax = plt.subplots(figsize=(9, 7))

        # Log scale for intensity
        intensity_log = np.maximum(intensity, 1e-10)
        int_max = intensity.max()
        int_min = intensity_log[intensity_log > 0].min() if np.any(intensity_log > 0) else 1e-10

        if int_max > int_min and int_max > 0:
            vmin_log = max(int_min, int_max / 1e6)
            vmax_log = int_max

            if vmin_log >= vmax_log:
                vmin_log = vmax_log / 10

            im = ax.imshow(intensity_log, extent=extent, origin='lower',
                          cmap='viridis', aspect='auto',
                          norm=LogNorm(vmin=vmin_log, vmax=vmax_log))
        else:
            im = ax.imshow(intensity, extent=extent, origin='lower',
                          cmap='viridis', aspect='auto')

        ax.set_xlabel(x_label, fontsize=11)
        ax.set_ylabel(y_label, fontsize=11)
        ax.set_title(f'Unpolarized Field Intensity |E|² (Log Scale)\n'
                     f'λ = {wavelength:.1f} nm, avg of {n_pol} pols',
                     fontsize=12, fontweight='bold')

        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('|E|² (a.u.)', fontsize=11)

        z_plane = float(z_grid.flat[0]) if isinstance(z_grid, np.ndarray) else float(z_grid)
        sections = self.geometry.get_cross_section(z_plane)
        for section in sections:
            self._draw_material_boundary(ax, section, plane_type)

        plt.tight_layout()

        base_filename = f'field_intensity_unpolarized_{plane_type}'
        files = self._save_figure(fig, base_filename)
        if files:
            saved_files.extend(files)
        plt.close(fig)

        return saved_files        

    def _plot_field_comparison_with_unpolarized(self, pol_fields, unpol_field, wavelength):
        """Plot comparison of field enhancement: all polarizations + unpolarized."""
        saved_files = []
        n_pol = len(pol_fields)

        # Get grid info
        ref_field = pol_fields[0]
        x_grid = ref_field['x_grid']
        y_grid = ref_field['y_grid']
        z_grid = ref_field['z_grid']

        plane_type, extent, x_label, y_label = self._determine_plane(x_grid, y_grid, z_grid)

        # Create figure with n_pol + 1 subplots
        n_cols = n_pol + 1
        fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 5))

        if n_cols == 1:
            axes = [axes]

        # Find global vmin/vmax for consistent colorbar
        all_data = []
        for field in pol_fields:
            enh = field.get('enhancement')
            if enh is not None:
                if np.iscomplexobj(enh):
                    enh = np.abs(enh)
                all_data.append(enh.flatten())

        unpol_enh = unpol_field['enhancement']
        if not isinstance(unpol_enh, np.ndarray):
            unpol_enh = np.array([[unpol_enh]])
        elif unpol_enh.ndim == 0:
            unpol_enh = np.array([[unpol_enh.item()]])
        elif unpol_enh.ndim == 1:
            unpol_enh = unpol_enh.reshape(1, -1)
        if np.iscomplexobj(unpol_enh):
            unpol_enh = np.abs(unpol_enh)
        all_data.append(unpol_enh.flatten())

        all_data_flat = np.concatenate(all_data)
        valid_data = all_data_flat[~np.isnan(all_data_flat)]

        if len(valid_data) > 0:
            # Intensity enhancement is |E|²/|E₀|², must be non-negative
            vmin = max(0, np.percentile(valid_data, 1))
            vmax = np.percentile(valid_data, 99)

            # If vmax is very small or zero, use reasonable defaults
            if vmax <= vmin or vmax < 0.1:
                vmin = 0
                vmax = max(np.max(valid_data), 1.0)
        else:
            vmin, vmax = 0, 1

        # Plot each polarization
        for idx, field in enumerate(pol_fields):
            ax = axes[idx]
            enh = field.get('enhancement')
            pol_idx = field.get('polarization_idx', idx)

            if not isinstance(enh, np.ndarray):
                enh = np.array([[enh]])
            elif enh.ndim == 0:
                enh = np.array([[enh.item()]])
            elif enh.ndim == 1:
                enh = enh.reshape(1, -1)

            if np.iscomplexobj(enh):
                enh = np.abs(enh)

            enh_masked = np.ma.masked_invalid(enh)

            im = ax.imshow(enh_masked, extent=extent, origin='lower',
                          cmap='hot', aspect='auto', vmin=vmin, vmax=vmax)

            pol_label = self._get_polarization_label(pol_idx)
            ax.set_title(f'{pol_label}', fontsize=10, fontweight='bold')
            ax.set_xlabel(x_label, fontsize=9)
            ax.set_ylabel(y_label, fontsize=9)

            z_plane = float(z_grid.flat[0]) if isinstance(z_grid, np.ndarray) else float(z_grid)
            sections = self.geometry.get_cross_section(z_plane)
            for section in sections:
                self._draw_material_boundary(ax, section, plane_type)

        # Plot unpolarized
        ax = axes[-1]
        unpol_enh_masked = np.ma.masked_invalid(unpol_enh)

        im = ax.imshow(unpol_enh_masked, extent=extent, origin='lower',
                      cmap='hot', aspect='auto', vmin=vmin, vmax=vmax)

        ax.set_title(f'Unpolarized', fontsize=10, fontweight='bold')
        ax.set_xlabel(x_label, fontsize=9)
        ax.set_ylabel(y_label, fontsize=9)

        for section in sections:
            self._draw_material_boundary(ax, section, plane_type)

        # Add colorbar
        fig.subplots_adjust(right=0.9)
        cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
        cbar = fig.colorbar(im, cax=cbar_ax)
        cbar.set_label('|E|²/|E₀|²', fontsize=11)

        plt.suptitle(f'Intensity Enhancement Comparison (λ = {wavelength:.1f} nm)',
                    fontsize=12, fontweight='bold')

        base_filename = f'field_comparison_unpolarized_{plane_type}'
        files = self._save_figure(fig, base_filename)
        if files:
            saved_files.extend(files)
        plt.close(fig)

        return saved_files

    # ========================================================================
    # SURFACE CHARGE VISUALIZATION
    # ========================================================================

    def plot_surface_charge(self, data):
        """
        Create surface charge distribution plots for plasmon mode analysis.

        Generates:
        - 3D surface mesh with charge colormap (3 normalization methods)
        - 8-view 2D projections (+x, -x, +y, -y, +z, -z, gap+, gap-)
        - Moments analysis (dipole, quadrupole)

        Normalization methods:
        - linear: charge / max(|charge|)
        - percentile: charge / percentile(95), with clipping
        - power: PowerNorm(gamma=0.2) for enhanced visibility
        """
        if 'surface_charge' not in data or not data['surface_charge']:
            if self.verbose:
                print("  No surface charge data available")
            return []

        saved_files = []

        separator = CoreShellSeparator(self.config)
        is_core_shell = separator.is_core_shell_structure()
        if is_core_shell and self.verbose:
            print("  Core-shell structure detected — will generate cutaway views")

        for sc_data in data['surface_charge']:
            # Extract data
            wavelength = sc_data['wavelength']
            polarization = sc_data['polarization']
            pol_idx = sc_data.get('polarization_idx', 1)
            vertices = sc_data['vertices']
            faces = sc_data['faces']
            centroids = sc_data['centroids']
            normals = sc_data.get('normals')
            charge = sc_data['charge']

            # Skip if critical data is missing
            if wavelength is None or charge is None or centroids is None:
                if self.verbose:
                    print(f"  Skipping incomplete surface charge data (pol={pol_idx})")
                continue

            if self.verbose:
                print(f"  Processing surface charge: λ={wavelength:.1f}nm, pol={pol_idx}")

            # Calculate moments
            moments = self._calculate_moments(centroids, charge, sc_data.get('areas'))

            # Detect gap facing faces for 8-view plot
            gap_faces = self._detect_gap_facing_faces(centroids, normals)

            # Create 3D plots (percentile normalization only)
            files_3d = self._plot_surface_charge_3d(
                vertices, faces, charge, wavelength, polarization,
                pol_idx, moments, 'percentile'
            )
            saved_files.extend(files_3d)

            # Create 8-view 2D projections (percentile normalization only)
            files_2d = self._plot_surface_charge_2d_8views(
                centroids, normals, charge, wavelength, polarization,
                pol_idx, moments, gap_faces, 'percentile'
            )
            saved_files.extend(files_2d)

            # Core-shell cutaway views (percentile norm only)
            if is_core_shell:
                core_mask = separator.get_core_mask(centroids)
                shell_mask = separator.get_shell_mask(centroids)
                cutaway_mask = separator.get_cutaway_mask(centroids, vertices, faces)

                for mask, suf in [(core_mask, 'core'), (shell_mask, 'shell'), (cutaway_mask, 'cutaway')]:
                    files_3d = self._plot_surface_charge_3d(
                        vertices, faces, charge, wavelength, polarization,
                        pol_idx, moments, 'percentile',
                        face_mask=mask, suffix=suf
                    )
                    saved_files.extend(files_3d)

                    files_2d = self._plot_surface_charge_2d_8views(
                        centroids, normals, charge, wavelength, polarization,
                        pol_idx, moments, gap_faces, 'percentile',
                        face_mask=mask, suffix=suf
                    )
                    saved_files.extend(files_2d)

        return saved_files

    def _calculate_moments(self, centroids, charge, areas=None):
        """
        Calculate dipole and quadrupole moments from surface charge distribution.

        Returns:
            dict: {'dipole': [px, py, pz], 'dipole_mag': |p|, 'quadrupole_trace': Q_trace}
        """
        # Convert complex charge to real (MNPBEM returns complex surface charge)
        if np.iscomplexobj(charge):
            charge_real = np.real(charge)
        else:
            charge_real = charge

        # Center of charge (weighted average)
        if areas is not None:
            weights = np.abs(charge_real) * areas
        else:
            weights = np.abs(charge_real)

        total_weight = np.sum(weights) + 1e-30  # Avoid division by zero
        center = np.sum(centroids * weights[:, None], axis=0) / total_weight

        # Dipole moment: p = ∫ r * σ dS
        if areas is not None:
            dipole = np.sum(centroids * (charge_real * areas)[:, None], axis=0)
        else:
            dipole = np.sum(centroids * charge_real[:, None], axis=0)

        dipole_mag = np.linalg.norm(dipole)

        # Quadrupole trace (simplified): Tr(Q) = ∫ (3z² - r²) σ dS
        r_from_center = centroids - center
        r_sq = np.sum(r_from_center**2, axis=1)
        z_sq = r_from_center[:, 2]**2

        if areas is not None:
            q_trace = np.sum((3 * z_sq - r_sq) * charge_real * areas)
        else:
            q_trace = np.sum((3 * z_sq - r_sq) * charge_real)

        return {
            'dipole': dipole,
            'dipole_mag': dipole_mag,
            'quadrupole_trace': q_trace,
            'center': center,
        }

    def _plot_surface_charge_3d(self, vertices, faces, charge, wavelength, polarization,
                                  pol_idx, moments, norm_method='linear',
                                  face_mask=None, suffix=''):
        """Create 3D surface mesh plot with charge colormap.

        Args:
            norm_method: 'linear', 'percentile', or 'power'
        """
        from mpl_toolkits.mplot3d import Axes3D
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')

        # Handle mixed triangular/quadrilateral mesh
        faces_clean = self._process_faces_for_plotting(faces)

        # Get triangle vertices
        verts_tri = vertices[faces_clean]

        # Replicate charge values for split faces if needed
        charge_plot = self._replicate_charge_for_split_faces(faces, charge, faces_clean)

        # Convert complex charge to real (MNPBEM returns complex surface charge)
        if np.iscomplexobj(charge_plot):
            charge_plot = np.real(charge_plot)

        # Normalize charge based on method (on ALL charges for consistent color scale)
        charge_normalized, norm, vmin, vmax = self._normalize_charge(charge_plot, norm_method)

        # Apply face mask for core-shell visualization
        if face_mask is not None:
            expanded_mask = self._expand_mask_for_split_faces(faces, face_mask, faces_clean)
            verts_tri = verts_tri[expanded_mask]
            charge_normalized = charge_normalized[expanded_mask]
            if len(verts_tri) == 0:
                plt.close(fig)
                return []

        # Backface culling: remove faces pointing away from camera
        v0, v1, v2 = verts_tri[:, 0], verts_tri[:, 1], verts_tri[:, 2]
        tri_normals = np.cross(v1 - v0, v2 - v0)
        tri_normals /= (np.linalg.norm(tri_normals, axis=1, keepdims=True) + 1e-10)
        elev_rad = np.radians(ax.elev)
        azim_rad = np.radians(ax.azim)
        cam_dir = np.array([
            np.cos(elev_rad) * np.cos(azim_rad),
            np.cos(elev_rad) * np.sin(azim_rad),
            np.sin(elev_rad)
        ])
        # MNPBEM winding gives inward cross-product normals, so flip condition
        front_facing = np.sum(tri_normals * cam_dir, axis=1) < 0.1
        verts_tri = verts_tri[front_facing]
        charge_normalized = charge_normalized[front_facing]

        # Create 3D polygon collection
        poly = Poly3DCollection(verts_tri, alpha=0.9, edgecolor='k', linewidth=0.3)
        poly.set_array(charge_normalized)
        poly.set_cmap('RdBu_r')  # Red = positive, Blue = negative

        if norm is not None:
            poly.set_norm(norm)
        else:
            poly.set_clim(vmin, vmax)

        ax.add_collection3d(poly)

        # Set axis limits
        ax.set_xlim(vertices[:, 0].min(), vertices[:, 0].max())
        ax.set_ylim(vertices[:, 1].min(), vertices[:, 1].max())
        ax.set_zlim(vertices[:, 2].min(), vertices[:, 2].max())

        ax.set_xlabel('x (nm)', fontsize=11)
        ax.set_ylabel('y (nm)', fontsize=11)
        ax.set_zlabel('z (nm)', fontsize=11)

        # Format polarization label
        pol_str = self._format_vector_label(polarization)
        norm_label = {'linear': 'Linear', 'percentile': 'Percentile (95%)', 'power': 'Power (γ=0.2)'}
        view_type_labels = {'core': 'Core Only', 'shell': 'Shell Only', 'cutaway': 'Half-Cutaway'}
        view_label = view_type_labels.get(suffix, '')
        title_suffix = f' — {view_label}' if view_label else ''
        ax.set_title(f'Surface Charge Distribution (Plasmon Mode){title_suffix}\n'
                     f'λ = {wavelength:.1f} nm, Pol = {pol_str}, Norm: {norm_label[norm_method]}',
                     fontsize=12, fontweight='bold')

        # Add colorbar
        cbar = plt.colorbar(poly, ax=ax, pad=0.1, shrink=0.8)
        cbar.set_label('Normalized Surface Charge', fontsize=11)

        # Add moments info as text
        moment_text = f"Dipole: |p| = {moments['dipole_mag']:.2e} e·nm\n"
        moment_text += f"Q trace: {moments['quadrupole_trace']:.2e}"
        ax.text2D(0.02, 0.98, moment_text, transform=ax.transAxes,
                 fontsize=10, verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        # Equal aspect ratio - use actual data ranges for proper scaling
        x_range = vertices[:, 0].max() - vertices[:, 0].min()
        y_range = vertices[:, 1].max() - vertices[:, 1].min()
        z_range = vertices[:, 2].max() - vertices[:, 2].min()
        max_range = max(x_range, y_range, z_range)
        # Normalize to max_range to maintain proportions
        ax.set_box_aspect([x_range / max_range, y_range / max_range, z_range / max_range])

        plt.tight_layout()

        # Save with normalization method in filename
        base_filename = f'surface_charge_3d_pol{pol_idx}_lambda{wavelength:.0f}nm_{norm_method}'
        if suffix:
            base_filename = f'{base_filename}_{suffix}'
        saved = self._save_figure(fig, base_filename)
        plt.close(fig)

        return saved

    def _plot_surface_charge_2d_8views(self, centroids, normals, charge, wavelength, polarization,
                                        pol_idx, moments, gap_faces, norm_method='linear',
                                        face_mask=None, suffix=''):
        """Create 8-view 2D projections (+x, -x, +y, -y, +z, -z, gap+, gap-).

        Args:
            centroids: Face centroids (N x 3)
            normals: Face normal vectors (N x 3), can be None
            charge: Surface charge values (N,)
            wavelength: Wavelength in nm
            polarization: Polarization vector
            pol_idx: Polarization index
            moments: Dipole and quadrupole moments dict
            gap_faces: dict with 'particle1' and 'particle2' face indices for gap-facing surfaces
            norm_method: 'linear', 'percentile', or 'power'
        """
        fig, axes = plt.subplots(2, 4, figsize=(24, 12))

        # Convert complex charge to real (MNPBEM returns complex surface charge)
        if np.iscomplexobj(charge):
            charge = np.real(charge)

        # Normalize charge based on method
        charge_normalized, norm, vmin, vmax = self._normalize_charge(charge, norm_method)

        # Define standard 6 views: (view_name, direction, axis_indices, labels)
        standard_views = [
            ('+X view', 'x+', (1, 2), 'y (nm)', 'z (nm)'),
            ('-X view', 'x-', (1, 2), 'y (nm)', 'z (nm)'),
            ('+Y view', 'y+', (0, 2), 'x (nm)', 'z (nm)'),
            ('-Y view', 'y-', (0, 2), 'x (nm)', 'z (nm)'),
            ('+Z view', 'z+', (0, 1), 'x (nm)', 'y (nm)'),
            ('-Z view', 'z-', (0, 1), 'x (nm)', 'y (nm)'),
        ]

        # Plot standard 6 views
        for idx, (view_name, direction, axes_idx, xlabel, ylabel) in enumerate(standard_views):
            ax = axes.flat[idx]

            # Filter outer surface faces for this view direction
            outer_indices = self._detect_outer_surface_faces(centroids, normals, direction)

            if face_mask is not None and len(outer_indices) > 0:
                outer_indices = outer_indices[face_mask[outer_indices]]

            if len(outer_indices) > 0:
                # Get filtered centroids and charge
                filtered_centroids = centroids[outer_indices]
                filtered_charge = charge_normalized[outer_indices]

                # Project to 2D
                x_proj = filtered_centroids[:, axes_idx[0]]
                y_proj = filtered_centroids[:, axes_idx[1]]

                # Scatter plot with charge colormap
                if norm is not None:
                    scatter = ax.scatter(x_proj, y_proj, c=filtered_charge, cmap='RdBu_r',
                                        s=50, norm=norm, edgecolors='k', linewidth=0.3)
                else:
                    scatter = ax.scatter(x_proj, y_proj, c=filtered_charge, cmap='RdBu_r',
                                        s=50, vmin=vmin, vmax=vmax, edgecolors='k', linewidth=0.3)
            else:
                # No faces detected - show warning
                ax.text(0.5, 0.5, 'No outer surface\nfaces detected', ha='center', va='center',
                       transform=ax.transAxes, fontsize=12, color='gray')

            ax.set_xlabel(xlabel, fontsize=10)
            ax.set_ylabel(ylabel, fontsize=10)
            ax.set_title(view_name, fontsize=11, fontweight='bold')
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.3)

        # Plot Gap views (indices 6 and 7)
        gap_view_configs = [
            ('Gap+ (P1→Gap)', gap_faces.get('particle1', []), (1, 2), 'y (nm)', 'z (nm)'),
            ('Gap- (P2→Gap)', gap_faces.get('particle2', []), (1, 2), 'y (nm)', 'z (nm)'),
        ]

        for idx, (view_name, face_indices, axes_idx, xlabel, ylabel) in enumerate(gap_view_configs):
            ax = axes.flat[6 + idx]

            if face_mask is not None and len(face_indices) > 0:
                face_indices = np.asarray(face_indices)
                face_indices = face_indices[face_mask[face_indices]]

            if len(face_indices) > 0:
                # Filter centroids and charge for gap-facing faces
                gap_centroids = centroids[face_indices]
                gap_charge = charge_normalized[face_indices]

                # Project to 2D
                x_proj = gap_centroids[:, axes_idx[0]]
                y_proj = gap_centroids[:, axes_idx[1]]

                # Scatter plot
                if norm is not None:
                    scatter = ax.scatter(x_proj, y_proj, c=gap_charge, cmap='RdBu_r',
                                        s=80, norm=norm, edgecolors='k', linewidth=0.3)
                else:
                    scatter = ax.scatter(x_proj, y_proj, c=gap_charge, cmap='RdBu_r',
                                        s=80, vmin=vmin, vmax=vmax, edgecolors='k', linewidth=0.3)
            else:
                ax.text(0.5, 0.5, 'No gap faces\ndetected', ha='center', va='center',
                       transform=ax.transAxes, fontsize=12, color='gray')

            ax.set_xlabel(xlabel, fontsize=10)
            ax.set_ylabel(ylabel, fontsize=10)
            ax.set_title(view_name, fontsize=11, fontweight='bold', color='darkred')
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.3)

        # Add colorbar
        fig.subplots_adjust(right=0.92)
        cbar_ax = fig.add_axes([0.94, 0.15, 0.012, 0.7])
        cbar = fig.colorbar(scatter, cax=cbar_ax)
        cbar.set_label('Normalized Charge', fontsize=11)

        # Overall title
        pol_str = self._format_vector_label(polarization)
        norm_label = {'linear': 'Linear', 'percentile': 'Percentile (95%)', 'power': 'Power (γ=0.2)'}
        view_type_labels = {'core': 'Core Only', 'shell': 'Shell Only', 'cutaway': 'Half-Cutaway'}
        view_label = view_type_labels.get(suffix, '')
        title_suffix = f' — {view_label}' if view_label else ''
        fig.suptitle(f'Surface Charge Distribution - 8 Views{title_suffix}\n'
                     f'λ = {wavelength:.1f} nm, Pol = {pol_str}, Norm: {norm_label[norm_method]}',
                     fontsize=13, fontweight='bold')

        # Add moments info
        moment_text = f"Dipole: p = [{moments['dipole'][0]:.2e}, {moments['dipole'][1]:.2e}, {moments['dipole'][2]:.2e}] e·nm\n"
        moment_text += f"|p| = {moments['dipole_mag']:.2e} e·nm\n"
        moment_text += f"Quadrupole trace: {moments['quadrupole_trace']:.2e}"
        fig.text(0.02, 0.02, moment_text, fontsize=10,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))

        plt.tight_layout(rect=[0, 0.05, 0.92, 0.96])

        # Save with normalization method in filename
        base_filename = f'surface_charge_8views_pol{pol_idx}_lambda{wavelength:.0f}nm_{norm_method}'
        if suffix:
            base_filename = f'{base_filename}_{suffix}'
        saved = self._save_figure(fig, base_filename)
        plt.close(fig)

        return saved

    def _normalize_charge(self, charge, method='linear'):
        """
        Normalize surface charge using different methods.

        Args:
            charge: Real-valued charge array
            method: 'linear', 'percentile', or 'power'

        Returns:
            tuple: (charge_normalized, norm_object, vmin, vmax)
                - For linear/percentile: norm_object is None, use vmin/vmax
                - For power: norm_object is PowerNorm, vmin/vmax are None
        """
        if method == 'linear':
            # Standard linear normalization: charge / max(|charge|)
            charge_max = np.max(np.abs(charge))
            charge_normalized = charge / (charge_max + 1e-10)
            return charge_normalized, None, -1, 1

        elif method == 'percentile':
            # Percentile-based normalization: use 95th percentile as max
            # Values above 95th percentile are clipped to ±1 (still colored)
            percentile_95 = np.percentile(np.abs(charge), 95)
            if percentile_95 < 1e-10:
                percentile_95 = np.max(np.abs(charge))
            charge_normalized = charge / (percentile_95 + 1e-10)
            # Clip to [-1, 1] so gap regions (above 95th percentile) show as max color
            charge_normalized = np.clip(charge_normalized, -1, 1)
            return charge_normalized, None, -1, 1

        elif method == 'power':
            # Power normalization: enhances visibility of small values
            # gamma < 1 compresses large values and expands small values
            charge_max = np.max(np.abs(charge))
            charge_normalized = charge / (charge_max + 1e-10)
            # PowerNorm requires positive values, so we handle sign separately
            # Use symmetric power scaling: sign(x) * |x|^gamma
            gamma = 0.2
            charge_power = np.sign(charge_normalized) * np.abs(charge_normalized) ** gamma
            # PowerNorm for colorbar (applied to already power-transformed data)
            return charge_power, None, -1, 1

        else:
            raise ValueError(f"Unknown normalization method: {method}")

    def _detect_gap_facing_faces(self, centroids, normals):
        """
        Detect faces that are facing the gap region in a dimer structure.

        Gap direction is assumed to be along x-axis (standard dimer configuration).
        - Particle 1: located at x < 0, gap-facing surface has normal ≈ [+1, 0, 0]
        - Particle 2: located at x > 0, gap-facing surface has normal ≈ [-1, 0, 0]

        Args:
            centroids: Face centroids (N x 3)
            normals: Face normal vectors (N x 3), can be None

        Returns:
            dict: {'particle1': indices, 'particle2': indices}
        """
        if normals is None:
            # Cannot detect without normals
            return {'particle1': [], 'particle2': []}

        # Find the gap center (approximately at x=0 for symmetric dimer)
        x_coords = centroids[:, 0]
        x_min, x_max = x_coords.min(), x_coords.max()
        gap_center_x = (x_min + x_max) / 2

        # Threshold for considering a face as "gap-facing"
        # Normal should be pointing towards the gap (dot product with gap direction)
        normal_threshold = 0.5  # cos(60°) - face normal within 60° of gap direction

        # Gap direction vectors
        gap_dir_p1 = np.array([1, 0, 0])   # Particle 1 faces +x (towards gap)
        gap_dir_p2 = np.array([-1, 0, 0])  # Particle 2 faces -x (towards gap)

        # Normalize normals
        normals_normalized = normals / (np.linalg.norm(normals, axis=1, keepdims=True) + 1e-10)

        # Particle 1: x < gap_center and normal pointing towards +x
        p1_mask = (x_coords < gap_center_x) & (np.dot(normals_normalized, gap_dir_p1) > normal_threshold)

        # Particle 2: x > gap_center and normal pointing towards -x
        p2_mask = (x_coords > gap_center_x) & (np.dot(normals_normalized, gap_dir_p2) > normal_threshold)

        # Get indices
        p1_indices = np.where(p1_mask)[0]
        p2_indices = np.where(p2_mask)[0]

        return {'particle1': p1_indices, 'particle2': p2_indices}

    def _detect_outer_surface_faces(self, centroids, normals, direction, position_threshold=None):
        """
        Detect faces on the outer surface for a given viewing direction.
        Uses the same approach as gap view: position + normal vector filtering.

        Args:
            centroids: Face centroids (N x 3)
            normals: Face normal vectors (N x 3), can be None
            direction: 'x+', 'x-', 'y+', 'y-', 'z+', 'z-'
            position_threshold: Distance threshold in nm from the extreme surface.
                               If None, automatically calculated as 15% of the structure's
                               minimum extent to properly include rounded edges/corners.

        Returns:
            np.ndarray: Indices of outer surface faces
        """
        # Auto-calculate threshold based on structure extent if not specified
        # This ensures rounded edges/corners are properly included
        if position_threshold is None:
            extent = centroids.max(axis=0) - centroids.min(axis=0)
            position_threshold = min(extent) * 0.15  # 15% of minimum extent
            # Ensure minimum threshold of 1nm for small structures
            position_threshold = max(position_threshold, 1.0)

        if normals is None:
            # Without normals, use position-only filtering
            return self._detect_outer_surface_position_only(centroids, direction, position_threshold)

        # Configuration for each direction
        direction_config = {
            'x+': (0, np.array([1, 0, 0]), 1),   # axis=0, normal=[1,0,0], max side
            'x-': (0, np.array([-1, 0, 0]), -1), # axis=0, normal=[-1,0,0], min side
            'y+': (1, np.array([0, 1, 0]), 1),
            'y-': (1, np.array([0, -1, 0]), -1),
            'z+': (2, np.array([0, 0, 1]), 1),
            'z-': (2, np.array([0, 0, -1]), -1),
        }

        if direction not in direction_config:
            raise ValueError(f"Invalid direction: {direction}")

        axis, normal_dir, sign = direction_config[direction]
        coords = centroids[:, axis]

        # Threshold for considering a face as "outer surface"
        normal_threshold = 0.5  # cos(60°) - same as gap view

        # Normalize normals
        normals_normalized = normals / (np.linalg.norm(normals, axis=1, keepdims=True) + 1e-10)

        # Position condition: near the extreme value
        if sign > 0:  # + direction: near maximum
            coord_max = coords.max()
            position_mask = coords >= (coord_max - position_threshold)
        else:  # - direction: near minimum
            coord_min = coords.min()
            position_mask = coords <= (coord_min + position_threshold)

        # Normal condition: pointing towards the viewing direction
        normal_mask = np.dot(normals_normalized, normal_dir) > normal_threshold

        # Combine both conditions
        final_mask = position_mask & normal_mask
        indices = np.where(final_mask)[0]

        return indices

    def _detect_outer_surface_position_only(self, centroids, direction, position_threshold=None):
        """
        Fallback method when normals are not available.
        Uses only position-based filtering.
        """
        # Auto-calculate threshold if not specified
        if position_threshold is None:
            extent = centroids.max(axis=0) - centroids.min(axis=0)
            position_threshold = min(extent) * 0.15
            position_threshold = max(position_threshold, 1.0)

        direction_to_axis = {
            'x+': (0, 1), 'x-': (0, -1),
            'y+': (1, 1), 'y-': (1, -1),
            'z+': (2, 1), 'z-': (2, -1),
        }

        axis, sign = direction_to_axis[direction]
        coords = centroids[:, axis]

        if sign > 0:
            coord_extreme = coords.max()
            mask = coords >= (coord_extreme - position_threshold)
        else:
            coord_extreme = coords.min()
            mask = coords <= (coord_extreme + position_threshold)

        return np.where(mask)[0]

    def _process_faces_for_plotting(self, faces):
        """
        Process MNPBEM faces (triangular or quadrilateral) for matplotlib plotting.

        MNPBEM uses NaN to indicate triangular faces in a quadrilateral array.
        This function converts all faces to triangles.
        """
        faces_clean = []

        # MATLAB uses 1-based indexing, convert to 0-based
        faces_0based = faces - 1

        for face in faces_0based:
            if faces.shape[1] == 4:
                # Check if quadrilateral or triangle (NaN in 4th position)
                if not np.isnan(face[3]):
                    # Quadrilateral - split into two triangles
                    faces_clean.append([int(face[0]), int(face[1]), int(face[2])])
                    faces_clean.append([int(face[0]), int(face[2]), int(face[3])])
                else:
                    # Triangle
                    faces_clean.append([int(face[0]), int(face[1]), int(face[2])])
            else:
                # Pure triangular mesh
                faces_clean.append([int(face[0]), int(face[1]), int(face[2])])

        return np.array(faces_clean)

    def _replicate_charge_for_split_faces(self, faces, charge, faces_clean):
        """Replicate charge values for faces that were split from quads to triangles."""
        if len(faces_clean) == len(charge):
            # No splitting occurred
            return charge

        # Some faces were split
        charge_plot = []
        face_idx = 0

        for orig_face in faces:
            charge_plot.append(charge[face_idx])

            # If quad, duplicate charge for second triangle
            if faces.shape[1] == 4 and not np.isnan(orig_face[3]):
                charge_plot.append(charge[face_idx])

            face_idx += 1

        return np.array(charge_plot)

    def _expand_mask_for_split_faces(self, faces, mask, faces_clean):
        if len(faces_clean) == len(mask):
            return mask

        expanded = np.empty(len(faces_clean), dtype=bool)
        out_idx = 0
        for i in range(len(faces)):
            expanded[out_idx] = mask[i]
            out_idx += 1
            if faces.shape[1] == 4 and not np.isnan(faces[i, 3]):
                expanded[out_idx] = mask[i]
                out_idx += 1

        return expanded

    # ================================================================
    # Surface Charge Phase Analysis
    # ================================================================

    def plot_surface_charge_phase_analysis(self, data):
        """
        Create Re/Im/Amplitude/Phase surface charge plots for Fano resonance analysis.

        For each surface charge entry, generates:
        - Re[σ]: Real part (in-phase with excitation)
        - Im[σ]: Imaginary part (out-of-phase, π/2 shifted)
        - |σ|: Amplitude
        - arg(σ): Phase angle (-π to +π)

        All saved to surface_charge_phase/ subfolder.
        """
        if 'surface_charge' not in data or not data['surface_charge']:
            if self.verbose:
                print("  No surface charge data available for phase analysis")
            return []

        # Create subfolder
        phase_dir = os.path.join(self.output_dir, 'surface_charge_phase')
        os.makedirs(phase_dir, exist_ok=True)

        saved_files = []

        # Define the four components to plot
        components = [
            ('real', 'Re[σ]', 'RdBu_r', True),     # (key, label, cmap, symmetric)
            ('imag', 'Im[σ]', 'RdBu_r', True),
            ('amplitude', '|σ|', 'hot', False),
            ('phase', 'arg(σ)', 'twilight', False),
        ]

        for sc_data in data['surface_charge']:
            wavelength = sc_data['wavelength']
            polarization = sc_data['polarization']
            pol_idx = sc_data.get('polarization_idx', 1)
            vertices = sc_data['vertices']
            faces = sc_data['faces']
            centroids = sc_data['centroids']
            normals = sc_data.get('normals')
            charge = sc_data['charge']

            if wavelength is None or charge is None or centroids is None:
                continue

            if self.verbose:
                print(f"  Phase analysis: λ={wavelength:.1f}nm, pol={pol_idx}")

            # Ensure charge is complex
            charge_complex = np.asarray(charge, dtype=complex)

            # Detect gap faces
            gap_faces = self._detect_gap_facing_faces(centroids, normals)

            # Extract four components
            charge_components = {
                'real': np.real(charge_complex),
                'imag': np.imag(charge_complex),
                'amplitude': np.abs(charge_complex),
                'phase': np.angle(charge_complex),  # radians, [-π, +π]
            }

            for comp_key, comp_label, cmap, symmetric in components:
                comp_data = charge_components[comp_key]

                # 8-view plot
                files_2d = self._plot_charge_component_8views(
                    centroids, normals, comp_data, wavelength, polarization,
                    pol_idx, gap_faces, comp_key, comp_label, cmap, symmetric,
                    phase_dir
                )
                saved_files.extend(files_2d)

                # 3D plot
                files_3d = self._plot_charge_component_3d(
                    vertices, faces, charge_complex, comp_key, comp_label,
                    cmap, symmetric, wavelength, polarization, pol_idx,
                    phase_dir
                )
                saved_files.extend(files_3d)

        return saved_files

    def _plot_charge_component_8views(self, centroids, normals, comp_data,
                                      wavelength, polarization, pol_idx,
                                      gap_faces, comp_key, comp_label,
                                      cmap, symmetric, save_dir):
        """
        Create 8-view 2D projection for a single charge component.

        Args:
            comp_data: Real-valued array (one of Re, Im, |σ|, arg(σ))
            comp_key: String key for filename ('real', 'imag', 'amplitude', 'phase')
            comp_label: Display label (e.g. 'Re[σ]')
            cmap: Colormap name
            symmetric: If True, colorbar is symmetric around 0
            save_dir: Directory to save output
        """
        fig, axes = plt.subplots(2, 4, figsize=(24, 12))

        # Normalize
        if comp_key == 'phase':
            # Phase: fixed range [-π, +π], no normalization needed
            comp_normalized = comp_data
            vmin, vmax = -np.pi, np.pi
            cbar_label = 'Phase (rad)'
        elif symmetric:
            # Re/Im: percentile-based symmetric normalization
            p95 = np.percentile(np.abs(comp_data), 95)
            if p95 < 1e-10:
                p95 = np.max(np.abs(comp_data)) + 1e-30
            comp_normalized = np.clip(comp_data / p95, -1, 1)
            vmin, vmax = -1, 1
            cbar_label = f'Normalized {comp_label}'
        else:
            # Amplitude: [0, max] with percentile
            p95 = np.percentile(comp_data, 95)
            if p95 < 1e-10:
                p95 = np.max(comp_data) + 1e-30
            comp_normalized = np.clip(comp_data / p95, 0, 1)
            vmin, vmax = 0, 1
            cbar_label = f'Normalized {comp_label}'

        # Standard 6 views
        standard_views = [
            ('+X view', 'x+', (1, 2), 'y (nm)', 'z (nm)'),
            ('-X view', 'x-', (1, 2), 'y (nm)', 'z (nm)'),
            ('+Y view', 'y+', (0, 2), 'x (nm)', 'z (nm)'),
            ('-Y view', 'y-', (0, 2), 'x (nm)', 'z (nm)'),
            ('+Z view', 'z+', (0, 1), 'x (nm)', 'y (nm)'),
            ('-Z view', 'z-', (0, 1), 'x (nm)', 'y (nm)'),
        ]

        scatter = None

        for idx, (view_name, direction, axes_idx, xlabel, ylabel) in enumerate(standard_views):
            ax = axes.flat[idx]
            outer_indices = self._detect_outer_surface_faces(centroids, normals, direction)

            if len(outer_indices) > 0:
                filtered_centroids = centroids[outer_indices]
                filtered_comp = comp_normalized[outer_indices]
                x_proj = filtered_centroids[:, axes_idx[0]]
                y_proj = filtered_centroids[:, axes_idx[1]]
                scatter = ax.scatter(x_proj, y_proj, c=filtered_comp, cmap=cmap,
                                     s=50, vmin=vmin, vmax=vmax, edgecolors='k', linewidth=0.3)
            else:
                ax.text(0.5, 0.5, 'No outer surface\nfaces detected', ha='center', va='center',
                        transform=ax.transAxes, fontsize=12, color='gray')

            ax.set_xlabel(xlabel, fontsize=10)
            ax.set_ylabel(ylabel, fontsize=10)
            ax.set_title(view_name, fontsize=11, fontweight='bold')
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.3)

        # Gap views
        gap_view_configs = [
            ('Gap+ (P1→Gap)', gap_faces.get('particle1', []), (1, 2), 'y (nm)', 'z (nm)'),
            ('Gap- (P2→Gap)', gap_faces.get('particle2', []), (1, 2), 'y (nm)', 'z (nm)'),
        ]

        for idx, (view_name, face_indices, axes_idx, xlabel, ylabel) in enumerate(gap_view_configs):
            ax = axes.flat[6 + idx]

            if len(face_indices) > 0:
                gap_centroids = centroids[face_indices]
                gap_comp = comp_normalized[face_indices]
                x_proj = gap_centroids[:, axes_idx[0]]
                y_proj = gap_centroids[:, axes_idx[1]]
                scatter = ax.scatter(x_proj, y_proj, c=gap_comp, cmap=cmap,
                                     s=80, vmin=vmin, vmax=vmax, edgecolors='k', linewidth=0.3)
            else:
                ax.text(0.5, 0.5, 'No gap faces\ndetected', ha='center', va='center',
                        transform=ax.transAxes, fontsize=12, color='gray')

            ax.set_xlabel(xlabel, fontsize=10)
            ax.set_ylabel(ylabel, fontsize=10)
            ax.set_title(view_name, fontsize=11, fontweight='bold', color='darkred')
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.3)

        # Colorbar
        if scatter is not None:
            fig.subplots_adjust(right=0.92)
            cbar_ax = fig.add_axes([0.94, 0.15, 0.012, 0.7])
            cbar = fig.colorbar(scatter, cax=cbar_ax)
            cbar.set_label(cbar_label, fontsize=11)
            if comp_key == 'phase':
                cbar.set_ticks([-np.pi, -np.pi/2, 0, np.pi/2, np.pi])
                cbar.set_ticklabels(['-π', '-π/2', '0', 'π/2', 'π'])

        # Title
        pol_str = self._format_vector_label(polarization)
        fig.suptitle(f'Surface Charge {comp_label} - 8 Views\n'
                     f'λ = {wavelength:.1f} nm, Pol = {pol_str}',
                     fontsize=13, fontweight='bold')

        plt.tight_layout(rect=[0, 0.02, 0.92, 0.96])

        # Save to phase subfolder
        base_filename = f'charge_{comp_key}_8views_pol{pol_idx}_lambda{wavelength:.0f}nm'
        saved = self._save_figure_to_dir(fig, base_filename, save_dir)
        plt.close(fig)
        return saved

    def _plot_charge_component_3d(self, vertices, faces, charge_complex,
                                   comp_key, comp_label, cmap, symmetric,
                                   wavelength, polarization, pol_idx, save_dir):
        """
        Create 3D surface mesh plot for a single charge component.
        """
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')

        # Process faces
        faces_clean = self._process_faces_for_plotting(faces)
        verts_tri = vertices[faces_clean]

        # Extract component from complex charge (per-face)
        charge_for_faces = self._replicate_charge_for_split_faces(faces, charge_complex, faces_clean)

        if comp_key == 'real':
            comp_data = np.real(charge_for_faces)
        elif comp_key == 'imag':
            comp_data = np.imag(charge_for_faces)
        elif comp_key == 'amplitude':
            comp_data = np.abs(charge_for_faces)
        else:  # phase
            comp_data = np.angle(charge_for_faces)

        # Normalize
        if comp_key == 'phase':
            comp_plot = comp_data
            vmin, vmax = -np.pi, np.pi
        elif symmetric:
            p95 = np.percentile(np.abs(comp_data), 95)
            if p95 < 1e-10:
                p95 = np.max(np.abs(comp_data)) + 1e-30
            comp_plot = np.clip(comp_data / p95, -1, 1)
            vmin, vmax = -1, 1
        else:
            p95 = np.percentile(comp_data, 95)
            if p95 < 1e-10:
                p95 = np.max(comp_data) + 1e-30
            comp_plot = np.clip(comp_data / p95, 0, 1)
            vmin, vmax = 0, 1

        # Backface culling
        v0, v1, v2 = verts_tri[:, 0], verts_tri[:, 1], verts_tri[:, 2]
        tri_normals = np.cross(v1 - v0, v2 - v0)
        tri_normals /= (np.linalg.norm(tri_normals, axis=1, keepdims=True) + 1e-10)
        elev_rad = np.radians(ax.elev)
        azim_rad = np.radians(ax.azim)
        cam_dir = np.array([
            np.cos(elev_rad) * np.cos(azim_rad),
            np.cos(elev_rad) * np.sin(azim_rad),
            np.sin(elev_rad)
        ])
        front_facing = np.sum(tri_normals * cam_dir, axis=1) < 0.1
        verts_tri = verts_tri[front_facing]
        comp_plot = comp_plot[front_facing]

        # Create polygon collection
        poly = Poly3DCollection(verts_tri, alpha=0.9, edgecolor='k', linewidth=0.3)
        poly.set_array(comp_plot)
        poly.set_cmap(cmap)
        poly.set_clim(vmin, vmax)
        ax.add_collection3d(poly)

        # Set axis limits
        all_verts = vertices
        margin = 5
        ax.set_xlim(all_verts[:, 0].min() - margin, all_verts[:, 0].max() + margin)
        ax.set_ylim(all_verts[:, 1].min() - margin, all_verts[:, 1].max() + margin)
        ax.set_zlim(all_verts[:, 2].min() - margin, all_verts[:, 2].max() + margin)
        ax.set_xlabel('x (nm)')
        ax.set_ylabel('y (nm)')
        ax.set_zlabel('z (nm)')

        # Colorbar
        cbar = fig.colorbar(poly, ax=ax, shrink=0.6, pad=0.1)
        if comp_key == 'phase':
            cbar.set_label('Phase (rad)', fontsize=11)
            cbar.set_ticks([-np.pi, -np.pi/2, 0, np.pi/2, np.pi])
            cbar.set_ticklabels(['-π', '-π/2', '0', 'π/2', 'π'])
        elif symmetric:
            cbar.set_label(f'Normalized {comp_label}', fontsize=11)
        else:
            cbar.set_label(f'Normalized {comp_label}', fontsize=11)

        # Title
        pol_str = self._format_vector_label(polarization)
        ax.set_title(f'Surface Charge {comp_label}\n'
                     f'λ = {wavelength:.1f} nm, Pol = {pol_str}',
                     fontsize=13, fontweight='bold')

        # Aspect ratio
        x_range = vertices[:, 0].max() - vertices[:, 0].min()
        y_range = vertices[:, 1].max() - vertices[:, 1].min()
        z_range = vertices[:, 2].max() - vertices[:, 2].min()
        max_range = max(x_range, y_range, z_range)
        ax.set_box_aspect([x_range / max_range, y_range / max_range, z_range / max_range])

        plt.tight_layout()

        base_filename = f'charge_{comp_key}_3d_pol{pol_idx}_lambda{wavelength:.0f}nm'
        saved = self._save_figure_to_dir(fig, base_filename, save_dir)
        plt.close(fig)
        return saved

    def _save_figure_to_dir(self, fig, base_filename, save_dir):
        """Save figure to a specific directory (for subfolder output)."""
        saved_files = []
        for fmt in self.plot_format:
            filepath = os.path.join(save_dir, f'{base_filename}.{fmt}')
            fig.savefig(filepath, dpi=self.dpi, bbox_inches='tight')
            saved_files.append(filepath)
            if self.verbose:
                print(f"    Saved: {filepath}")
        return saved_files




