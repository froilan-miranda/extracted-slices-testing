# Slice Extraction Testing Module

This is a minimal testing environment for debugging MRI slice extraction coordinate transformation issues.

## Problem Summary

The `slice_extractor.py` module extracts 2D slices from 3D MRI volumes with complex coordinate transformations and rotations. The main issues involve:

1. **Coordinate system mismatch** between frontend and backend systems
2. **Voxel spacing discrepancies** causing position errors
3. **Complex rotation handling** with multiple special cases
4. **Hardcoded coordinate bounds** that may not generalize

## Setup

1. Install Python dependencies:
```bash
pip install -r requirements.txt
```

2. Verify installation:
```bash
python test_slice_extraction.py --help
```

## Usage

### Basic Test (No Rotation)
```bash
python test_slice_extraction.py
```

This uses default parameters matching typical production values:
- Center: (-6.42, -25.92, 30.255)
- Dimensions: (220, 220, 0)
- No rotation (axial slices)
- 1 slice, 5mm thick

### Test with Custom Parameters
```bash
python test_slice_extraction.py \
    --centerX -10 \
    --centerY -30 \
    --centerZ 25 \
    --dimensionsX 200 \
    --dimensionsY 200 \
    --numberOfSlices 3 \
    --thickness 3
```

### Test with Rotation
For a 45-degree rotation around the X-axis:
```bash
python test_slice_extraction.py \
    --xDirectionX 1 --xDirectionY 0 --xDirectionZ 0 \
    --yDirectionX 0 --yDirectionY 0.707 --yDirectionZ -0.707 \
    --zDirectionX 0 --zDirectionY 0.707 --zDirectionZ 0.707
```

### Test Different Volume Patterns
```bash
# Uniform volume (all voxels = 1)
python test_slice_extraction.py --pattern ones

# Checkerboard pattern
python test_slice_extraction.py --pattern checkerboard

# Nested spheres
python test_slice_extraction.py --pattern sphere

# Anatomical-like structure
python test_slice_extraction.py --pattern anatomical
```

### Save Input Volume for Comparison
```bash
python test_slice_extraction.py --save-input --pattern anatomical
```

## Output Files

All output files are saved to the `output/` subdirectory (created automatically):
- `output/extracted_slices_*.nii.gz` - The extracted slice(s)
- `output/input_volume_*.nii.gz` - The input volume (if --save-input is used)

### Recommended Viewers
- **ITK-SNAP** (free, cross-platform): http://www.itksnap.org
- **3D Slicer** (free, cross-platform): https://www.slicer.org
- **FSLeyes** (free, cross-platform): https://fsl.fmrib.ox.ac.uk/fsl/fslwiki/FSLeyes
- **MRIcron** (free, cross-platform): https://www.nitrc.org/projects/mricron

## Key Files

- `slice_extractor.py` - The main module with coordinate transformation issues
- `test_slice_extraction.py` - Test harness for the mathematician consultant
- `logger.py` - Simple logging module
- `requirements.txt` - Python dependencies

## Understanding the Coordinate Systems

The module handles two coordinate systems:

1. **Frontend System**: User-provided coordinates
   - X axis: Points left (negative = right)
   - Y axis: Standard
   - Z axis: Standard

2. **Backend System**: Internal processing coordinates
   - X axis: Points right (standard)
   - Y axis: May be negated
   - Z axis: Standard

The transformation matrix attempts to convert between these systems but has accumulated complexity over time.

## Testing Recommendations

1. **Start Simple**: Test with no rotation first to verify basic extraction
2. **Test Each Axis**: Rotate around one axis at a time
3. **Compare Patterns**: Use different volume patterns to visualize issues
4. **Check Boundaries**: Test with centers near volume edges
5. **Verify Consistency**: Same parameters should always give same results

## Known Issues to Investigate

1. **Line 134-143**: Frontend to backend transformation logic
2. **Line 96-101**: Hardcoded Y-axis bounds (-126.25 to 90.05)
3. **Line 219-293**: Complex rotation type detection and handling
4. **Line 316-362**: Trilinear interpolation offset correction
5. **Line 61-70**: Voxel spacing vs header spacing mismatch

## Expected Behavior

For a correct implementation:
- Extracted slices should be centered at the specified coordinates
- Rotation should not introduce position offsets
- Slice thickness and spacing should be accurate
- Results should be consistent across different volume patterns