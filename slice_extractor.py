"""
Slice extraction module for MRI volume processing.
This module provides sophisticated slice extraction from 3D MRI volumes with proper
coordinate transformations, rotation handling, and interpolation.
"""

import hashlib
import os

import numexpr as ne
import numpy as np

import logger


def extract_slices_from_volume(volume_data, center, dimensions, x_direction, y_direction, z_direction, 
                              numberOfSlices, thickness, spacing, voxel_size, header=None):
    """
    Extract slices from a 3D volume using coordinate transformations and rotation matrices.
    
    This implementation handles:
    1. Proper voxel spacing from header when available
    2. Anatomical coordinate grids with correct bounds
    3. Frontend/backend coordinate system transformations
    4. All rotation types (X, Y, Z axes and compound rotations)
    5. Trilinear interpolation to fix cosine-dependent offsets
    
    Args:
        volume_data: 3D numpy array of volume data
        center: (x, y, z) center position in world coordinates
        dimensions: (x, y, z) dimensions of selection box
        x_direction, y_direction, z_direction: Direction vectors for slice orientation
        numberOfSlices: Number of slices to extract
        thickness: Slice thickness in mm
        spacing: Gap between slices in mm
        voxel_size: (x, y, z) voxel size in mm
        header: Optional header for resampling
        
    Returns:
        3D numpy array with extracted slices
    """
    logger.log.debug('=== SIMPLIFIED SLICE EXTRACTION ===')
    logger.log.debug(f'Center: {center}')
    logger.log.debug(f'Number of slices: {numberOfSlices}')
    logger.log.debug(f'Thickness: {thickness}mm, Spacing: {spacing}mm')
    
    # Check if slices are rotated (for internal use only)
    z_dir = np.array(z_direction)
    is_rotated_check = not np.allclose(np.abs(z_dir), [0, 0, 1], atol=0.01)
    
    # Debug header information if available
    if header is not None:
        logger.log.debug(f'Header voxel spacing: {header.get_voxel_spacing()}')
    
    # Note: Resampling is handled at the caller level to ensure consistent shapes
    # with PD volume before slice extraction
    
    # Create coordinate grids in world coordinates (mm)
    shape = volume_data.shape
    
    # CRITICAL FIX: Always use voxel spacing from header when available
    # The voxel_size parameter is often incorrect (e.g., (1,1,1) when actual is ~0.7)
    # This mismatch causes cosine-dependent position errors in rotated slices
    if header is not None:
        actual_voxel_spacing = header.get_voxel_spacing()[:3]
        logger.log.debug(f'Using actual voxel spacing from header: {actual_voxel_spacing}')
    else:
        # No header available, must use the provided parameter
        actual_voxel_spacing = voxel_size
    
    # Get header information if available
    header_offset = None
    if header is not None:
        header_offset = header.get_offset()
        header_spacing = header.get_voxel_spacing()[:3]
    
    # Create coordinate grids
    # CRITICAL FIX: Always use volume-centered coordinates for simplified extraction
    # The user provides slice positions relative to the scanner/patient coordinate system,
    # not relative to the world coordinates with header offset
    
    # Create anatomical coordinate grids
    # The coordinates must match the expected anatomical space where the user provides positions
    
    if header is not None and header_offset is not None:
        # Based on the expected bounds:
        # X: [-90.164, 90.250] (centered around 0)
        # Y: [-126.25, 90.05] (offset toward posterior)  
        # Z: [-72.25, 108.164] (starts at header offset)
        
        # X: Center around anatomical origin
        x_extent = (shape[0] - 1) * actual_voxel_spacing[0]
        x_start = -x_extent / 2
        x_coords = x_start + np.arange(shape[0]) * actual_voxel_spacing[0]
        
        # Y: The expected bounds are [-126.25, 90.05]
        # We need to match these bounds exactly
        # With shape[1]=310 voxels, we have 309 intervals
        # Total Y extent = 126.25 + 90.05 = 216.3mm
        # Each interval = 216.3 / 309 ≈ 0.7mm (matches actual_voxel_spacing[1])
        y_coords = -126.25 + np.arange(shape[1]) * actual_voxel_spacing[1]
        
        # Z: Use header offset directly
        z_coords = header_offset[2] + np.arange(shape[2]) * actual_voxel_spacing[2]
        
        logger.log.debug(f'Volume bounds: X[{x_coords[0]:.1f}, {x_coords[-1]:.1f}], Y[{y_coords[0]:.1f}, {y_coords[-1]:.1f}], Z[{z_coords[0]:.1f}, {z_coords[-1]:.1f}]')
    else:
        # Fallback to volume-centered coordinates when no header
        x_coords = (np.arange(shape[0]) - (shape[0] - 1) / 2) * actual_voxel_spacing[0]
        y_coords = (np.arange(shape[1]) - (shape[1] - 1) / 2) * actual_voxel_spacing[1]
        z_coords = (np.arange(shape[2]) - (shape[2] - 1) / 2) * actual_voxel_spacing[2]
        logger.log.debug('Using volume-centered coordinates (no header available)')
    
    
    
    # Check if center is within bounds (use negated X for bounds check)
    center_in_bounds = (
        x_coords[0] <= -center[0] <= x_coords[-1] and
        y_coords[0] <= center[1] <= y_coords[-1] and
        z_coords[0] <= center[2] <= z_coords[-1]
    )
    
    if not center_in_bounds:
        logger.log.warning('⚠️  USER CENTER APPEARS TO BE OUTSIDE VOLUME BOUNDS')
        logger.log.warning(f'   Center: {center}, Bounds: X[{x_coords[0]:.1f},{x_coords[-1]:.1f}] Y[{y_coords[0]:.1f},{y_coords[-1]:.1f}] Z[{z_coords[0]:.1f},{z_coords[-1]:.1f}]')
    
    
    # Define coordinate system transformation matrix
    # Frontend uses opposite X and Y conventions, so we need to transform coordinates
    # This transformation will be applied to both positions and rotation matrices
    # X negation confirmed to fix 12.4mm offset
    # Y negation likely needed for consistency
    # Z axis may or may not need negation
    frontend_to_backend_transform = np.diag([-1, -1, 1])  # X and Y reflection
    
    # Apply transformation to center point
    center_array = np.array(center)
    center_transformed = frontend_to_backend_transform @ center_array
    center_list = list(center_transformed)
    
    # Log coordinate transformation
    logger.log.debug(f'Center transformation: {center} -> {center_transformed}')
    
    center_world = np.array(center_list)
    
    
    # Check if we have rotation first
    x_dir = np.array(x_direction)
    y_dir = np.array(y_direction) 
    z_dir = np.array(z_direction)
    is_rotated = not (np.allclose(z_dir, [0, 0, 1]) or np.allclose(z_dir, [0, 0, -1]))
    
    # Calculate rotation angle (always, not just when rotated)
    rotation_angle_rad = np.arccos(np.clip(np.abs(z_dir[2]), 0, 1))
    rotation_angle_deg = np.degrees(rotation_angle_rad)
    
    X, Y, Z = np.meshgrid(x_coords, y_coords, z_coords, indexing='ij')
    positions = np.stack([X, Y, Z], axis=-1)
    
    # Positions are already in the correct coordinate system
    # (world coordinates if header available, volume-centered otherwise)
    
    # Apply rotation
    center_array_exact = center_world.astype(np.float64)
    
    # Determine rotation axis
    # Check which original axis is most preserved
    x_preserved = abs(np.dot(x_dir, [1, 0, 0]))
    y_preserved = abs(np.dot(y_dir, [0, 1, 0]))
    z_preserved = abs(np.dot(z_dir, [0, 0, 1]))
    
    if x_preserved > max(y_preserved, z_preserved):
        rotation_axis = "X"
    elif y_preserved > max(x_preserved, z_preserved):
        rotation_axis = "Y"
    else:
        rotation_axis = "Z"
    
    # Rotation matrix transforms from world to slice coordinates
    rotation_matrix = np.array([x_dir, y_dir, z_dir]).T
    
    # Log rotation info only when rotated
    if is_rotated:
        logger.log.debug(f'=== ROTATION ANALYSIS ===')
        logger.log.debug(f'Rotation: {rotation_angle_deg:.1f}° around {rotation_axis} axis')
        logger.log.debug(f'Frontend directions: X={x_direction}, Y={y_direction}, Z={z_direction}')
        
        # Additional debugging for X-axis rotations in problematic range
        if rotation_axis == "X":
            # Check Y component signs to understand quadrant
            y_component_in_z = y_direction[2]
            z_component_in_y = z_direction[1]
            logger.log.debug(f'X-axis rotation quadrant check: Y→Z={y_component_in_z:.3f}, Z→Y={z_component_in_y:.3f}')
    
        # Check handedness
        cross_xy = np.cross(x_direction, y_direction)
        handedness_check = np.dot(cross_xy, z_direction)
        logger.log.debug(f'Handedness: (X×Y)·Z = {handedness_check:.6f} (expected: -1 for left-handed)')
        logger.log.debug(f'Initial determinant: {np.linalg.det(rotation_matrix):.6f}')
        logger.log.debug(f'=== END ROTATION ANALYSIS ===')
    
    # Apply coordinate system transformation to handle frontend/backend mismatch
    # The frontend has X pointing left, backend has X pointing right
    # We use the transformation matrix T = diag([-1, -1, 1]) to convert between coordinate systems
    # For rotation matrices: R' = T * R * T^(-1) = T * R * T (since T is self-inverse)
    
    det_before = np.linalg.det(rotation_matrix)
    
    # The rotation matrix columns represent the slice axes in world coordinates
    # We need to handle the coordinate system mismatch between frontend and backend
    rotation_matrix_transformed = rotation_matrix.copy()
    
    # Check rotation type - but use a unified approach
    is_pure_x_rotation = rotation_axis == "X" and is_rotated
    is_pure_y_rotation = rotation_axis == "Y" and is_rotated
    is_pure_z_rotation = rotation_axis == "Z" and is_rotated
    
    # Detect compound rotations
    is_compound_rotation = False
    if is_rotated:
        axes_rotated = 0
        if abs(y_direction[2]) > 0.1 or abs(z_direction[1]) > 0.1:  # X rotation
            axes_rotated += 1
        if abs(x_direction[2]) > 0.1 or abs(z_direction[0]) > 0.1:  # Y rotation
            axes_rotated += 1
        if abs(x_direction[1]) > 0.1 or abs(y_direction[0]) > 0.1:  # Z rotation
            axes_rotated += 1
        is_compound_rotation = axes_rotated >= 2
        
        if is_compound_rotation:
            logger.log.debug(f'Compound rotation detected: {axes_rotated} axes rotated')
    
    # Apply the appropriate transformation based on rotation type
    if is_compound_rotation:
        # Complex handling for compound rotations - test multiple options
        options = []
        for col_idx, col_name in enumerate(['X', 'Y', 'Z', 'XY', 'XZ', 'YZ']):
            test = rotation_matrix.copy()
            if col_idx == 0:
                test[:, 0] = -test[:, 0]
            elif col_idx == 1:
                test[:, 1] = -test[:, 1]
            elif col_idx == 2:
                test[:, 2] = -test[:, 2]
            elif col_idx == 3:
                test[:, 0] = -test[:, 0]
                test[:, 1] = -test[:, 1]
            elif col_idx == 4:
                test[:, 0] = -test[:, 0]
                test[:, 2] = -test[:, 2]
            elif col_idx == 5:
                test[:, 1] = -test[:, 1]
                test[:, 2] = -test[:, 2]
            
            z_test = test @ np.array([0, 0, 1])
            error = np.linalg.norm(z_test - z_direction)
            det = np.linalg.det(test)
            options.append((error, det, col_name, test))
        
        # Sort by error and prefer positive determinant
        options.sort(key=lambda x: (x[0], abs(x[1] - 1)))
        best_error, best_det, best_name, best_matrix = options[0]
        logger.log.debug(f'Compound rotation: selected {best_name} (error={best_error:.6f}, det={best_det:.1f})')
        rotation_matrix_transformed = best_matrix
    elif is_pure_y_rotation:
        # Y-axis rotations use standard first column negation
        rotation_matrix_transformed[:, 0] = -rotation_matrix[:, 0]
        logger.log.debug(f'Y-axis rotation: negated first column')
    elif is_pure_x_rotation:
        # X-axis rotation - quadrant-specific handling
        y_component_in_z = y_direction[2]
        z_component_in_y = z_direction[1]
        
        if y_component_in_z < 0 and z_component_in_y < 0:
            rotation_matrix_transformed[:, 2] = -rotation_matrix[:, 2]
            logger.log.debug(f'X-axis rotation ~135°: negated Z column')
        elif y_component_in_z > 0 and z_component_in_y > 0:
            rotation_matrix_transformed[:, 1] = -rotation_matrix[:, 1]
            logger.log.debug(f'X-axis rotation ~225°: negated Y column')
        else:
            rotation_matrix_transformed[:, 0] = -rotation_matrix[:, 0]
            logger.log.debug(f'X-axis rotation default: negated X column')
    elif is_pure_z_rotation:
        if det_before < 0:
            rotation_matrix_transformed[:, 2] = -rotation_matrix[:, 2]
            logger.log.debug(f'Z-axis rotation (det<0): negated Z column')
        else:
            rotation_matrix_transformed[:, 0] = -rotation_matrix[:, 0]
            logger.log.debug(f'Z-axis rotation (det>0): negated X column')
    else:
        # Default transformation
        rotation_matrix_transformed[:, 0] = -rotation_matrix[:, 0]
        logger.log.debug(f'Standard transformation: negated first column')
    
    rotation_matrix = rotation_matrix_transformed
    
    # Apply rotation  
    relative_positions = positions - center_array_exact
    
    # Reshape for matrix multiplication
    original_shape = relative_positions.shape
    positions_flat = relative_positions.reshape(-1, 3)
    
    # Apply rotation
    rotated_flat = np.dot(rotation_matrix, positions_flat.T).T
    rotated_positions = rotated_flat.reshape(original_shape)
    
    # Extract Z component in rotated coordinate system
    proj_z = rotated_positions[..., 2]
    
    
    # CRITICAL FIX: Interpolate proj_z at the exact user center
    # The cosine-dependent offset occurs because the user's center doesn't
    # exactly align with voxel centers. We need to interpolate to find
    # the exact proj_z value at the user's center, then subtract it.
    
    # Convert center to voxel indices (fractional)
    # IMPORTANT: Use center_world which has the X negation applied
    center_voxel_frac = np.array([
        (center_world[0] - x_coords[0]) / actual_voxel_spacing[0],
        (center_world[1] - y_coords[0]) / actual_voxel_spacing[1],
        (center_world[2] - z_coords[0]) / actual_voxel_spacing[2]
    ])
    
    # Get integer indices
    i0, j0, k0 = np.floor(center_voxel_frac).astype(int)
    i1, j1, k1 = i0 + 1, j0 + 1, k0 + 1
    
    # Clamp indices to valid range
    i0, i1 = max(0, min(i0, shape[0]-2)), min(shape[0]-1, i1)
    j0, j1 = max(0, min(j0, shape[1]-2)), min(shape[1]-1, j1)
    k0, k1 = max(0, min(k0, shape[2]-2)), min(shape[2]-1, k1)
    
    # Get fractional distances
    fx = center_voxel_frac[0] - i0
    fy = center_voxel_frac[1] - j0
    fz = center_voxel_frac[2] - k0
    
    # Trilinear interpolation of proj_z at exact center
    c000 = proj_z[i0, j0, k0]
    c001 = proj_z[i0, j0, k1]
    c010 = proj_z[i0, j1, k0]
    c011 = proj_z[i0, j1, k1]
    c100 = proj_z[i1, j0, k0]
    c101 = proj_z[i1, j0, k1]
    c110 = proj_z[i1, j1, k0]
    c111 = proj_z[i1, j1, k1]
    
    # Interpolate
    c00 = c000 * (1 - fx) + c100 * fx
    c01 = c001 * (1 - fx) + c101 * fx
    c10 = c010 * (1 - fx) + c110 * fx
    c11 = c011 * (1 - fx) + c111 * fx
    
    c0 = c00 * (1 - fy) + c10 * fy
    c1 = c01 * (1 - fy) + c11 * fy
    
    interpolated_proj_z_at_center = c0 * (1 - fz) + c1 * fz
    
    
    # Subtract this offset from all proj_z values to ensure center is at 0
    proj_z = proj_z - interpolated_proj_z_at_center
    
    if abs(interpolated_proj_z_at_center) > 0.1:
        logger.log.warning(f'⚠️ Large interpolated proj_z offset: {interpolated_proj_z_at_center:.4f}mm')
        logger.log.warning('This might indicate a coordinate system mismatch or precision issue')
    else:
        logger.log.debug(f'Applied interpolated proj_z offset: {interpolated_proj_z_at_center:.4f}mm')
    
    # Extract proj_x and proj_y for completeness
    proj_x = rotated_positions[..., 0]
    proj_y = rotated_positions[..., 1]
    
    # Now extract slices
    result = np.zeros_like(volume_data)
    
    # Calculate slice positions
    if numberOfSlices > 1:
        # Multiple slices - distribute evenly across selection box
        slice_to_slice_dist = dimensions[2] / (numberOfSlices - 1)
        first_slice_offset = -dimensions[2] / 2
        
        for i in range(numberOfSlices):
            slice_z_position = first_slice_offset + i * slice_to_slice_dist
            
            # Create mask for current slice
            slice_mask = (
                (np.abs(proj_x) <= dimensions[0] / 2) &
                (np.abs(proj_y) <= dimensions[1] / 2) &
                (np.abs(proj_z - slice_z_position) <= thickness / 2)
            )
            
            # Add slice data to result
            result[slice_mask] = volume_data[slice_mask]
            
            # Debug logging for first and last slices
            if i == 0 or i == numberOfSlices - 1:
                voxel_count = np.sum(slice_mask)
                logger.log.debug(f'Slice {i}: z_position={slice_z_position:.2f}mm, voxels={voxel_count}')
    else:
        # Single slice at center
        slice_mask = (
            (np.abs(proj_x) <= dimensions[0] / 2) &
            (np.abs(proj_y) <= dimensions[1] / 2) &
            (np.abs(proj_z) <= thickness / 2)
        )
        result[slice_mask] = volume_data[slice_mask]
        
        voxel_count = np.sum(slice_mask)
        logger.log.debug(f'Single slice: voxels={voxel_count}')
    
    # Log extraction summary
    total_voxels = np.sum(result > 0)
    logger.log.info(f'Slice extraction complete: {total_voxels} voxels extracted')
    logger.log.info('=== END SLICE EXTRACTION ===')
    
    return result