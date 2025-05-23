# Coloring STL Relief Models

This repository contains two Python scripts developed by Magic Leon Studio: `relief_uv_mapping_vm.py` and `obj_vertex_shader.py`. These scripts are designed to process 3D models and textures, enabling the application of textures to OBJ files and the generation of UV-mapped OBJ files from STL models.

## Development Team
- **Name**: Magic Leon Studio
- **Mission**: To provide innovative and efficient solutions for 3D model processing and texture mapping.

## Script Descriptions

### `relief_uv_mapping_vm.py`
This is a pre - execution script for `obj_vertex_shader.py`. It takes an STL relief model file and a PNG reference image as input, and outputs an OBJ relief model file with a material definition (MTL) and a UV - mapped texture image (JPG).

#### Inputs
- An STL relief model file.
- A PNG reference image.

#### Outputs
- An OBJ relief model file with UV mapping.
- A corresponding MTL material file.
- A JPG texture image.

#### Configuration
The script uses the `cfg_uvm.ini` configuration file, which should contain the following sections:
- `[Paths]`: Specifies the paths for the input image, input STL file, and output OBJ file.
- `[Options]`: Allows you to set options such as whether to show the UV mapping visualization.

### `obj_vertex_shader.py`
This script processes an OBJ file, applies a texture based on UV coordinates and material definitions, and generates an output OBJ file with vertex colors or MTL material references.

#### Inputs
- An OBJ file.
- An MTL file (optional).
- A texture image file.

#### Outputs
- An OBJ file with applied texture.
- An optional MTL file if `use_mtl` is set to `True` in the configuration.

#### Configuration
The script uses the `cfg_shd.json` configuration file, which contains settings such as the paths to the input files, output file, material properties, and whether to use an MTL file.

## Installation
1. Make sure you have Python installed on your system (Python 3.6 or higher is recommended).
2. Install the required libraries by running the following command:
```bash
pip install numpy matplotlib trimesh pillow
```

## Usage

### `relief_uv_mapping_vm.py`
Run the script with the following command:
```bash
python relief_uv_mapping_vm.py --config cfg_uvm.ini
```

### `obj_vertex_shader.py`
Run the script with the following command:
```bash
python obj_vertex_shader.py --config cfg_shd.json
```

## File Structure
- `relief_uv_mapping_vm.py`: The main script for relief UV mapping.
- `obj_vertex_shader.py`: The main script for OBJ vertex shading.
- `cfg_uvm.ini`: Configuration file for the relief UV mapping script.
- `cfg_shd.json`: Configuration file for the OBJ vertex shading script.

## Notes
- Ensure that all input files exist and have the correct paths specified in the configuration files.
- If you encounter any issues during the execution of the scripts, check the error messages printed in the console for more information.

## License
This project is licensed under the [MIT License](https://opensource.org/licenses/MIT). Feel free to use, modify, and distribute the code as needed.