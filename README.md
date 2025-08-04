# Coloring STL Relief Models

This repository contains a collection of Python scripts developed by Magic Leon Studio for processing 3D models and textures. The primary focus is on enabling the application of textures to OBJ files and generating UV-mapped OBJ files from STL models, with additional tools for color transformation and image processing.

## Development Team
- **Name**: Magic Leon Studio
- **Mission**: To provide innovative and efficient solutions for 3D model processing, texture mapping, and color transformation.

## Script Descriptions

### `relief_uv_mapping_vm.py`
This script processes STL relief models and generates UV-mapped OBJ files. It serves as a pre-processing step for `obj_vertex_shader.py`.

#### Inputs
- An STL relief model file.
- A PNG reference image.

#### Outputs
- An OBJ relief model file with UV mapping.
- A corresponding MTL material file.
- A JPG texture image.

#### Configuration
The script uses the `cfg_uvm.ini` configuration file with the following sections:
- `[Paths]`: Specifies paths for input image, input STL file, and output files.
- `[Options]`: Allows setting options such as UV mapping visualization.

### `obj_vertex_shader.py`
This script processes OBJ files, applies textures based on UV coordinates and material definitions, and generates output OBJ files with vertex colors or MTL material references.

#### Inputs
- An OBJ file.
- An MTL file (optional).
- A texture image file.

#### Outputs
- An OBJ file with applied texture.
- An optional MTL file if `use_mtl` is set to `True` in the configuration.

#### Configuration
The script uses the `cfg_shd.json` configuration file containing settings for input/output paths, material properties, and MTL usage.

### `color_transformer.py`
This script handles color transformations and conversions based on the provided configuration and color sheets.

#### Inputs
- Configuration file (`cfg_trans.ini`).
- Color sheet data (`color_sheet.json` or Excel files in the `colors` directory).

#### Outputs
- Transformed color data.
- Processed color sheets (optional).

#### Configuration
The script uses the `cfg_trans.ini` configuration file with sections for color transformation parameters and input/output paths.

### `img_utils` Module
This module contains utility functions for image processing:
- `img_asym_down.py`: Provides asymmetric downsampling functionality.
- `low_pass_func.py`: Implements low-pass filtering for images.

## Installation
1. Make sure you have Python installed on your system (Python 3.6 or higher is recommended).
2. Install the required libraries by running the following command:
```bash
pip install numpy matplotlib trimesh pillow pandas openpyxl
```

## Usage

### `relief_uv_mapping_vm.py`
```bash
python relief_uv_mapping_vm.py --config cfg_uvm.ini
```

### `obj_vertex_shader.py`
```bash
python obj_vertex_shader.py --config cfg_shd.json
```

### `color_transformer.py`
```bash
python color_transformer.py --config cfg_trans.ini
```

## File Structure
- `relief_uv_mapping_vm.py`: Main script for relief UV mapping.
- `obj_vertex_shader.py`: Main script for OBJ vertex shading.
- `color_transformer.py`: Script for color transformations.
- `cfg_uvm.ini`: Configuration for relief UV mapping.
- `cfg_shd.json`: Configuration for OBJ vertex shading.
- `cfg_trans.ini`: Configuration for color transformation.
- `color_sheet.json`: Color sheet data in JSON format.
- `colors/`: Directory containing color reference files and converters:
  - `color_sheet.xlsx`: Excel file with color reference data.
  - `color_sheet_converter.py`: Tool to convert color sheets between formats.
  - `ref_figs/`: Reference figures for color validation.
- `img_utils/`: Directory with image processing utilities.
- `test_img/`: Directory containing test images for processing.

## Notes
- Ensure all input files exist and have correct paths specified in configuration files.
- For color transformations, ensure the color sheet data is properly formatted.
- Test images in the `test_img` directory can be used to validate the processing pipeline.
- If you encounter issues, check console error messages for more information.

## License
This project is licensed under the [MIT License](https://opensource.org/licenses/MIT). Feel free to use, modify, and distribute the code as needed.