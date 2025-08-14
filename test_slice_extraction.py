"""
Test harness for slice extraction module.
Allows mathematician consultant to test coordinate transformations and rotations.
"""

import numpy as np
import nibabel as nib
from slice_extractor import extract_slices_from_volume
import os
import argparse
from datetime import datetime


class MockHeader:
    """Mock header class for testing without actual MRI data."""
    def __init__(self, voxel_spacing=None, offset=None):
        # Use production values if not specified
        if voxel_spacing is None:
            voxel_spacing = (0.7020000219345093, 0.699999988079071, 0.7020000219345093)
        if offset is None:
            offset = (0, 0, -72.25)  # Z offset to match production bounds
        self.voxel_spacing = voxel_spacing
        self.offset = offset
    
    def get_voxel_spacing(self):
        return self.voxel_spacing + (1,)  # Add 4th dimension for compatibility
    
    def get_offset(self):
        return self.offset


def generate_synthetic_volume(shape=(256, 310, 256), pattern='ones'):
    """
    Generate synthetic MRI-like volume for testing.
    
    Args:
        shape: Volume dimensions (x, y, z)
        pattern: Type of test pattern ('ones', 'checkerboard', 'sphere', 'gradient', 'anatomical')
    
    Returns:
        3D numpy array with test pattern
    """
    volume = np.zeros(shape, dtype=np.float32)
    
    if pattern == 'ones':
        # Fill entire volume with value 1
        volume.fill(1.0)
    
    elif pattern == 'checkerboard':
        # 3D checkerboard pattern
        block_size = 20
        for i in range(0, shape[0], block_size * 2):
            for j in range(0, shape[1], block_size * 2):
                for k in range(0, shape[2], block_size * 2):
                    volume[i:i+block_size, j:j+block_size, k:k+block_size] = 1000
                    volume[i+block_size:i+2*block_size, j+block_size:j+2*block_size, k:k+block_size] = 1000
                    volume[i:i+block_size, j+block_size:j+2*block_size, k+block_size:k+2*block_size] = 1000
                    volume[i+block_size:i+2*block_size, j:j+block_size, k+block_size:k+2*block_size] = 1000
    
    elif pattern == 'sphere':
        # Nested spheres at center
        center = np.array(shape) // 2
        for i in range(shape[0]):
            for j in range(shape[1]):
                for k in range(shape[2]):
                    dist = np.sqrt((i-center[0])**2 + (j-center[1])**2 + (k-center[2])**2)
                    if dist < 30:
                        volume[i, j, k] = 2000
                    elif dist < 60:
                        volume[i, j, k] = 1500
                    elif dist < 90:
                        volume[i, j, k] = 1000
                    elif dist < 120:
                        volume[i, j, k] = 500
    
    elif pattern == 'gradient':
        # Linear gradients along each axis
        for i in range(shape[0]):
            volume[i, :, :] += i * 1000 / shape[0]
        for j in range(shape[1]):
            volume[:, j, :] += j * 500 / shape[1]
        for k in range(shape[2]):
            volume[:, :, k] += k * 300 / shape[2]
    
    elif pattern == 'anatomical':
        # Simple anatomical-like structures
        # Brain-like ellipsoid
        center = np.array(shape) // 2
        for i in range(shape[0]):
            for j in range(shape[1]):
                for k in range(shape[2]):
                    # Ellipsoid equation
                    val = ((i-center[0])/80)**2 + ((j-center[1])/100)**2 + ((k-center[2])/90)**2
                    if val < 1:
                        # Gray matter
                        volume[i, j, k] = 800 + 200 * (1 - val)
                        # White matter core
                        if val < 0.5:
                            volume[i, j, k] = 1200
        
        # Add some "ventricles" (dark regions)
        ventricle_center1 = center + [20, 0, 10]
        ventricle_center2 = center + [-20, 0, 10]
        for i in range(shape[0]):
            for j in range(shape[1]):
                for k in range(shape[2]):
                    dist1 = np.sqrt((i-ventricle_center1[0])**2 + (j-ventricle_center1[1])**2 + (k-ventricle_center1[2])**2)
                    dist2 = np.sqrt((i-ventricle_center2[0])**2 + (j-ventricle_center2[1])**2 + (k-ventricle_center2[2])**2)
                    if dist1 < 15 or dist2 < 15:
                        volume[i, j, k] = 100
    
    # Add some noise for realism (skip for 'ones' pattern to keep it clean)
    if pattern != 'ones':
        noise = np.random.normal(0, 10, shape)
        volume = np.maximum(0, volume + noise)
    
    return volume


def save_as_nifti(volume, filename, voxel_size=(0.7, 0.7, 0.7), origin=None):
    """
    Save volume as NIfTI file for visualization with correct coordinate bounds.
    
    Args:
        volume: 3D numpy array
        filename: Output filename (will add .nii.gz extension)
        voxel_size: Voxel dimensions in mm
        origin: Origin coordinates to match expected bounds
    """
    # Calculate origin to match expected bounds
    # Expected: X[-90.164, 90.25], Y[-126.25, 90.05], Z[-72.25, 108.164]
    shape = volume.shape
    
    if origin is None:
        # Calculate origin based on expected bounds for production volumes
        # For X: center should be around 0, so origin = -extent/2
        x_origin = -(shape[0] - 1) * voxel_size[0] / 2
        # For Y: bounds are [-126.25, 90.05], so origin = -126.25
        y_origin = -126.25
        # For Z: bounds start at -72.25
        z_origin = -72.25
    else:
        x_origin, y_origin, z_origin = origin
    
    # Create affine matrix with proper spacing and origin
    affine = np.eye(4)
    affine[0, 0] = voxel_size[0]  # X spacing
    affine[1, 1] = voxel_size[1]  # Y spacing  
    affine[2, 2] = voxel_size[2]  # Z spacing
    affine[0, 3] = x_origin  # X origin
    affine[1, 3] = y_origin  # Y origin
    affine[2, 3] = z_origin  # Z origin
    
    # Create NIfTI image
    nifti_img = nib.Nifti1Image(volume, affine)
    
    # Ensure filename has correct extension
    if not filename.endswith('.nii.gz') and not filename.endswith('.nii'):
        filename += '.nii.gz'
    
    # Save file
    nib.save(nifti_img, filename)
    
    # Calculate and display actual bounds
    x_min = x_origin
    x_max = x_origin + (shape[0] - 1) * voxel_size[0]
    y_min = y_origin
    y_max = y_origin + (shape[1] - 1) * voxel_size[1]
    z_min = z_origin
    z_max = z_origin + (shape[2] - 1) * voxel_size[2]
    
    print(f"Saved NIfTI file: {filename}")
    print(f"  Bounds: X[{x_min:.2f}, {x_max:.2f}], Y[{y_min:.2f}, {y_max:.2f}], Z[{z_min:.2f}, {z_max:.2f}]")


def run_test(args):
    """Run slice extraction test with specified parameters."""
    
    print("=" * 60)
    print("SLICE EXTRACTION TEST")
    print("=" * 60)
    
    # Create output directory if it doesn't exist
    output_dir = "output"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")
    
    # Generate synthetic volume
    print(f"Generating synthetic volume with pattern: {args.pattern}")
    volume = generate_synthetic_volume(shape=(256, 310, 256), pattern=args.pattern)
    
    # Create mock header - use production values by default unless overridden
    if args.use_custom_voxel_size:
        header = MockHeader(voxel_spacing=(args.voxel_size, args.voxel_size, args.voxel_size))
    else:
        # Use production header values
        header = MockHeader()  # Will use default production values
    
    # Build direction vectors from individual components
    x_direction = [args.xDirectionX, args.xDirectionY, args.xDirectionZ]
    y_direction = [args.yDirectionX, args.yDirectionY, args.yDirectionZ]
    z_direction = [args.zDirectionX, args.zDirectionY, args.zDirectionZ]
    
    # Build center and dimensions
    center = [args.centerX, args.centerY, args.centerZ]
    dimensions = [args.dimensionsX, args.dimensionsY, args.dimensionsZ]
    
    print(f"Center: {center}")
    print(f"Dimensions: {dimensions}")
    print(f"Direction vectors:")
    print(f"  X: {x_direction}")
    print(f"  Y: {y_direction}")
    print(f"  Z: {z_direction}")
    print(f"Number of slices: {args.numberOfSlices}")
    print(f"Slice thickness: {args.thickness}mm")
    print(f"Slice spacing: {args.spacing}mm")
    
    # Print actual voxel spacing being used
    actual_spacing = header.get_voxel_spacing()[:3]
    print(f"Voxel spacing: {actual_spacing}")
    
    # Check if this is a rotated slice
    z_dir = np.array(z_direction)
    is_rotated = not (np.allclose(z_dir, [0, 0, 1]) or np.allclose(z_dir, [0, 0, -1]))
    if is_rotated:
        rotation_angle = np.degrees(np.arccos(np.clip(np.abs(z_dir[2]), 0, 1)))
        print(f"Rotation detected: {rotation_angle:.1f}°")
    
    # Save input volume if requested
    if args.save_input:
        input_filename = os.path.join(output_dir, f"input_volume_{args.pattern}.nii.gz")
        save_as_nifti(volume, input_filename, voxel_size=actual_spacing)
    
    # Extract slices
    print("\nExtracting slices...")
    result = extract_slices_from_volume(
        volume_data=volume,
        center=center,
        dimensions=dimensions,
        x_direction=x_direction,
        y_direction=y_direction,
        z_direction=z_direction,
        numberOfSlices=args.numberOfSlices,
        thickness=args.thickness,
        spacing=args.spacing,
        voxel_size=actual_spacing,  # Use actual voxel spacing from header
        header=header
    )
    
    # Statistics
    extracted_voxels = np.sum(result > 0)
    max_value = np.max(result)
    mean_value = np.mean(result[result > 0]) if extracted_voxels > 0 else 0
    
    print(f"\nExtraction Results:")
    print(f"  Extracted voxels: {extracted_voxels}")
    print(f"  Max value: {max_value:.2f}")
    print(f"  Mean value (non-zero): {mean_value:.2f}")
    
    # Save output
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # Create descriptive filename
    rotation_desc = "rotated" if is_rotated else "axial"
    output_filename = os.path.join(output_dir, f"extracted_slices_{rotation_desc}_{timestamp}.nii.gz")
    save_as_nifti(result, output_filename, voxel_size=actual_spacing)
    
    print("\n" + "=" * 60)
    print("TEST COMPLETE")
    print("=" * 60)
    
    return result


def main():
    parser = argparse.ArgumentParser(description='Test slice extraction with exact production parameters')
    
    # Volume generation
    parser.add_argument('--pattern', type=str, default='ones',
                        choices=['ones', 'checkerboard', 'sphere', 'gradient', 'anatomical'],
                        help='Pattern for synthetic volume (default: ones)')
    
    # Center coordinates
    parser.add_argument('--centerX', type=float, default=-6.42,
                        help='Center X coordinate (default: -6.42)')
    parser.add_argument('--centerY', type=float, default=-25.92,
                        help='Center Y coordinate (default: -25.92)')
    parser.add_argument('--centerZ', type=float, default=30.255,
                        help='Center Z coordinate (default: 30.255)')
    
    # Dimensions
    parser.add_argument('--dimensionsX', type=float, default=220,
                        help='X dimension (default: 220)')
    parser.add_argument('--dimensionsY', type=float, default=220,
                        help='Y dimension (default: 220)')
    parser.add_argument('--dimensionsZ', type=float, default=0,
                        help='Z dimension (default: 0)')
    
    # X Direction vector
    parser.add_argument('--xDirectionX', type=float, default=1,
                        help='X direction X component (default: 1)')
    parser.add_argument('--xDirectionY', type=float, default=0,
                        help='X direction Y component (default: 0)')
    parser.add_argument('--xDirectionZ', type=float, default=0,
                        help='X direction Z component (default: 0)')
    
    # Y Direction vector
    parser.add_argument('--yDirectionX', type=float, default=0,
                        help='Y direction X component (default: 0)')
    parser.add_argument('--yDirectionY', type=float, default=1,
                        help='Y direction Y component (default: 1)')
    parser.add_argument('--yDirectionZ', type=float, default=0,
                        help='Y direction Z component (default: 0)')
    
    # Z Direction vector
    parser.add_argument('--zDirectionX', type=float, default=0,
                        help='Z direction X component (default: 0)')
    parser.add_argument('--zDirectionY', type=float, default=0,
                        help='Z direction Y component (default: 0)')
    parser.add_argument('--zDirectionZ', type=float, default=1,
                        help='Z direction Z component (default: 1)')
    
    # Slice parameters
    parser.add_argument('--numberOfSlices', type=int, default=1,
                        help='Number of slices to extract (default: 1)')
    parser.add_argument('--thickness', type=float, default=5,
                        help='Slice thickness in mm (default: 5)')
    parser.add_argument('--spacing', type=float, default=1.65,
                        help='Gap between slices in mm (default: 1.65)')
    
    # Voxel size
    parser.add_argument('--voxel-size', type=float, default=0.7,
                        help='Custom voxel size in mm for cubic voxels (only used with --use-custom-voxel-size)')
    parser.add_argument('--use-custom-voxel-size', action='store_true',
                        help='Use custom voxel size instead of production values')
    
    # Output options
    parser.add_argument('--save-input', action='store_true',
                        help='Also save the input volume as NIfTI')
    
    args = parser.parse_args()
    
    # Run test
    run_test(args)


if __name__ == '__main__':
    main()