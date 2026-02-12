## the script for relief uv mapping --------------------------------------------------------------
# input: .stl relief model file, .png reference image;
# output: .obj relief model file w/ material definition (.mtl) and uv_mapping texture image (.jpg)
##------------------------------------------------------------------------------------------------
## powered by Magic Leon Studio
## created time: 2025/05/20
## update time: 2025/06/22
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.image import imread
import argparse
import configparser
import re
import os
import struct
from trimesh import load_mesh, Trimesh
import trimesh.visual
from trimesh.visual import texture, ColorVisuals
from trimesh.visual.material import SimpleMaterial
from img_utils.img_asym_down import asymmetric_downsampling

def read_image(image_path):
    """Read an image file and return the image data"""
    try:
        if not os.path.exists(image_path):
            print(f"Error: Image file not found - {image_path}")
            return None
        
        image = imread(image_path)
        if image.shape[2] == 4:
            image = image[:, :, :3]
        print(f"Successfully read image: {image_path} (shape: {image.shape})")
        return image
    except Exception as e:
        print(f"Failed to read image: {e}")
        return None

def read_stl(stl_path):
    """Read an STL file and return vertices, faces, and normals"""
    try:
        if not os.path.exists(stl_path):
            print(f"Error: STL file not found - {stl_path}")
            return None, None, None
            
        print(f"Reading STL file: {stl_path}")
        mesh = load_mesh(stl_path)
        
        if mesh.is_empty:
            print("Error: Loaded mesh is empty")
            return None, None, None
            
        print(f"Successfully loaded STL: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")
        return mesh.vertices, mesh.faces, mesh
    except Exception as e:
        print(f"Failed to read STL with trimesh: {e}. Trying manual parsing...")
        try:
            with open(stl_path, 'rb') as f:
                header = f.read(80)
                f.seek(0)
                first_line = f.readline().decode('utf-8', errors='ignore').strip()
                
                if first_line.lower().startswith('solid'):
                    print("Parsing ASCII STL format")
                    vertices, faces, _ = read_ascii_stl(f)
                else:
                    print("Parsing binary STL format")
                    vertices, faces, _ = read_binary_stl(f)
                
                if vertices is not None and faces is not None:
                    print(f"Manual parse successful: {len(vertices)} vertices, {len(faces)} faces")
                    mesh = Trimesh(vertices=vertices, faces=faces)
                    return vertices, faces, mesh
                else:
                    print("Error: Failed to parse STL manually (empty data)")
                    return None, None, None
        except Exception as e2:
            print(f"Manual STL reading also failed: {e2}")
            return None, None, None

def read_ascii_stl(file):
    """Read ASCII STL file manually"""
    vertices = []
    faces = []
    
    vertex_pattern = re.compile(r'vertex\s+([\d\.\-e]+)\s+([\d\.\-e]+)\s+([\d\.\-e]+)')
    
    current_vertices = []
    face_count = 0
    
    for line in file:
        line = line.decode('utf-8', errors='ignore').strip()
        
        if line.lower().startswith('vertex'):
            match = vertex_pattern.search(line)
            if match:
                x, y, z = map(float, match.groups())
                vertices.append([x, y, z])
                current_vertices.append(len(vertices) - 1)
                
        if line.lower().startswith('endfacet'):
            if len(current_vertices) == 3:
                faces.append(current_vertices.copy())
                face_count += 1
            else:
                print(f"Skipping invalid face with {len(current_vertices)} vertices")
            current_vertices = []
    
    vertices = np.array(vertices)
    faces = np.array(faces)
    
    return vertices, faces, None

def read_binary_stl(file):
    """Read binary STL file manually"""
    # Skip the 80-byte header
    file.seek(80)
    
    # Read the number of triangles
    try:
        num_triangles = struct.unpack('<I', file.read(4))[0]
    except struct.error as e:
        print(f"Error reading triangle count: {e}")
        return None, None, None
    
    vertices = []
    faces = []
    vertex_index = 0
    
    for i in range(num_triangles):
        try:
            # Read normal
            file.read(12)
            
            # Read 3 vertices
            face_vertices = []
            for _ in range(3):
                x, y, z = struct.unpack('<fff', file.read(12))
                vertices.append([x, y, z])
                face_vertices.append(vertex_index)
                vertex_index += 1
            
            faces.append(face_vertices)
            
            # Skip the attribute byte count
            file.read(2)
        except Exception as e:
            print(f"Error reading triangle {i}: {e}")
            break
    
    vertices = np.array(vertices)
    faces = np.array(faces)
    
    return vertices, faces, None

def calculate_uv_coordinates(vertices):
    """Calculate UV coordinates with STL X axis corresponding to image width and Z axis to image height"""
    if len(vertices) == 0:
        print("Error: No vertices to calculate UV coordinates for")
        return np.array([]), np.array([])
    
    # using axis X as U coordinate (image width)
    # Using axis Z as V coordinate (image height)
    min_coords = np.min(vertices, axis=0)
    max_coords = np.max(vertices, axis=0)
    
    width = max_coords[0] - min_coords[0]  # range of axis X 
    height = max_coords[2] - min_coords[2]  # range of axis Z
    
    if width == 0:
        width = 1e-10
    if height == 0:
        height = 1e-10
    
    # horizontal flipping
    # u = 1.0 - (vertices[:, 0] - min_coords[0]) / width
    u = (vertices[:, 0] - min_coords[0]) / width
    
    # vertical mirroring
    v = (vertices[:, 2] - min_coords[2]) / height
    
    u = np.clip(u, 0, 0.9999)
    v = np.clip(v, 0, 0.9999)
    
    print(f"UV coordinates calculated: {len(u)} values")
    return u, v

def calculate_uv_coordinates_xyz(vertices):
    """Calculate UV coordinates with STL X axis corresponding to image width and Y axis to image height"""
    if len(vertices) == 0:
        print("Error: No vertices to calculate UV coordinates for")
        return np.array([]), np.array([])
    
    # using axis X as U coordinate (image width)
    # Using axis Y as V coordinate (image height)
    min_coords = np.min(vertices, axis=0)
    max_coords = np.max(vertices, axis=0)
    
    width = max_coords[0] - min_coords[0]  # range of axis X 
    height = max_coords[1] - min_coords[1]  # range of axis Y
    
    if width == 0:
        width = 1e-10
    if height == 0:
        height = 1e-10
    
    # horizontal flipping
    # u = 1.0 - (vertices[:, 0] - min_coords[0]) / width
    u = (vertices[:, 0] - min_coords[0]) / width
    
    # vertical mirroring
    v = (vertices[:, 1] - min_coords[1]) / height
    
    u = np.clip(u, 0, 0.9999)
    v = np.clip(v, 0, 0.9999)
    
    print(f"UV coordinates calculated: {len(u)} values")
    return u, v

def create_texture_mesh(vertices, faces, image, u, v):
    """Create a textured mesh using the provided image and UV coordinates"""
    if len(vertices) == 0 or len(faces) == 0:
        print("Error: No vertices or faces to create mesh")
        return None, None
    
    print(f"Creating textured mesh with {len(vertices)} vertices and {len(faces)} faces")
    
    # Create a trimesh object
    mesh = Trimesh(vertices=vertices, faces=faces)
    
    # Create texture coordinates
    texture_coords = np.column_stack((u, v))  # V has already been calculated
    
    # Create visual object with texture coordinates
    visual = texture.TextureVisuals(
        uv=texture_coords,
    )
    
    # Assign the visual to the mesh
    mesh.visual = visual
    
    return mesh, image

def write_obj_file(output_path, mesh, texture_image):
    """Write the mesh to an OBJ file with MTL material file"""
    if mesh is None:
        print("Error: Cannot write OBJ file - mesh is None")
        return False
    
    # Check output directory existence and write permissions
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        try:
            os.makedirs(output_dir)
            print(f"Created output directory: {output_dir}")
        except Exception as e:
            print(f"Error creating output directory: {e}")
            return False
    
    # Check if we can write to the directory
    test_file = os.path.join(output_dir, "test_write_permission.tmp")
    try:
        with open(test_file, 'w') as f:
            f.write('test')
        os.remove(test_file)
    except Exception as e:
        print(f"Error: Cannot write to output directory: {e}")
        return False
    
    # Determine base name for files
    base_name = os.path.splitext(os.path.basename(output_path))[0]
    mtl_file = f"{base_name}.mtl"
    texture_name = f"{base_name}.jpg"
    texture_path = os.path.join(output_dir, texture_name)
    
    print(f"Attempting to write OBJ file: {output_path}")
    print(f"MTL file: {mtl_file}")
    print(f"Texture image: {texture_path}")
    
    try:
        # Save the texture image
        plt.imsave(texture_path, texture_image)
        print(f"Texture image saved: {texture_path}")
        
        # Write MTL file
        mtl_path = os.path.join(output_dir, mtl_file)
        with open(mtl_path, 'w') as f:
            f.write(f"newmtl mls_default\n")
            f.write(f"Ka 1.000 1.000 1.000\n")
            f.write(f"Kd 1.000 1.000 1.000\n")
            f.write(f"Ks 0.000 0.000 0.000\n")
            f.write(f"d 1.0\n")
            f.write(f"Ns 0.0\n")
            f.write(f"illum 2\n")
            f.write(f"map_Kd {texture_name}\n")
        
        print(f"MTL file saved: {mtl_path}")
        
        # Write OBJ file with MTL reference
        with open(output_path, 'w') as f:
            # Write MTL reference
            f.write(f"mtllib {mtl_file}\n")
            f.write(f"o Object\n")
            
            # Write vertices
            for v in mesh.vertices:
                f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
            
            # Write texture coordinates
            for vt in mesh.visual.uv:
                f.write(f"vt {vt[0]:.6f} {vt[1]:.6f}\n")
            
            # Write faces with texture coordinates
            f.write(f"usemtl mls_default\n")
            for face in mesh.faces:
                f.write(f"f {face[0]+1}/{face[0]+1} {face[1]+1}/{face[1]+1} {face[2]+1}/{face[2]+1}\n")
        
        print(f"Successfully saved OBJ file: {output_path}")
        return True
            
    except Exception as e:
        print(f"Failed to write OBJ file: {e}")
        return False

def read_config(config_path):
    """Read configuration from an INI file"""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    config = configparser.ConfigParser()
    config.read(config_path)
    
    settings = {}
    if 'Paths' in config:
        settings['image_path'] = config['Paths'].get('image_path')
        settings['stl_path'] = config['Paths'].get('stl_path')
        settings['output_path'] = config['Paths'].get('output_path')
    
    if 'Options' in config:
        settings['show_uv_mapping'] = config['Options'].getboolean('show_uv_mapping', False)
        settings['uv_direction'] = config['Options'].get('uv_direction', 'xzy')
    
    if 'Params4CR' in config:    
        settings['img_asym_down'] = config['Params4CR'].getboolean('img_asym_down')
        settings['num_blocks'] = config['Params4CR'].getint('num_blocks')
        settings['max_angle'] = config['Params4CR'].getint('max_angle')
        settings['use_gpu'] = config['Params4CR'].getboolean('use_gpu', True)
        settings['display'] = config['Params4CR'].getboolean('display', False)

    
    required_params = ['image_path', 'stl_path', 'output_path']
    for param in required_params:
        if param not in settings or not settings[param]:
            raise ValueError(f"Missing required parameter in config: {param}")
    
    # Ensure output file has .obj extension
    if not settings['output_path'].lower().endswith('.obj'):
        settings['output_path'] += '.obj'
        print(f"Added .obj extension to output path: {settings['output_path']}")
    
    print(f"Configuration loaded from: {config_path}")
    return settings

def validate_config_file(config_path):
    """Simple validation of configuration file existence and basic format"""
    try:
        if not os.path.exists(config_path):
            print(f"Error: Configuration file '{config_path}' not found.")
            return False
            
        with open(config_path, 'r') as f:
            content = f.read()
            if not re.search(r'\[.*\]', content):
                print(f"Error: Configuration file '{config_path}' does not contain section headers.")
                print("The configuration file should be in INI format, for example:")
                print("[Paths]")
                print("image_path = input.jpg")
                print("stl_path = input.stl")
                print("output_path = output_texture.obj")
                print("[Options]")
                print("show_uv_mapping = false")
                return False
    except Exception as e:
        print(f"Error validating configuration file: {e}")
        return False
    
    print(f"Configuration file validated: {config_path}")
    return True

def main():
    parser = argparse.ArgumentParser(description='Map image colors to 3D model via UV mapping and export as OBJ')
    parser.add_argument('--config', required=True, help='Configuration file path')
    args = parser.parse_args()
    
    print("=== Starting UV Mapping and OBJ Export Process ===")
    
    if not validate_config_file(args.config):
        return
    
    try:
        settings = read_config(args.config)
        
        # Read image
        if settings['img_asym_down']:
            print("=== Starting Image Asymemetric Downsampling for Curv Relief ===")
            print(settings)
            res = asymmetric_downsampling(settings['image_path'], 
                                          settings['num_blocks'],
                                          settings['max_angle'],
                                          settings['use_gpu'],
                                          settings['display'])
            image = read_image(settings['image_path'].split('.')[0] + '_down.' + settings['image_path'].split('.')[1])
        else:
            image = read_image(settings['image_path'])
        
        if image is None:
            return
        
        # Read STL file
        vertices, faces, _ = read_stl(settings['stl_path'])
        if vertices is None or faces is None:
            print("Error: Failed to load STL file")
            return
        
        # Calculate UV coordinates with horizontal flip and vertical mirror
        if settings.get('uv_direction', 'xyz') == 'xyz':
            print("Calculating UV coordinates with STL X axis as U and Y axis as V")
            u, v = calculate_uv_coordinates_xyz(vertices)
        else:
            print("Calculating UV coordinates with STL X axis as U and Z axis as V")
            u, v = calculate_uv_coordinates(vertices)
        if len(u) == 0 or len(v) == 0:
            print("Error: Failed to calculate UV coordinates")
            return
        
        # Create textured mesh
        mesh = Trimesh(vertices=vertices, faces=faces)
        textured_mesh, texture_image = create_texture_mesh(vertices, faces, image, u, v)
        if textured_mesh is None:
            print("Error: Failed to create textured mesh")
            return
        
        # Write OBJ file
        success = write_obj_file(settings['output_path'], textured_mesh, texture_image)
        if not success:
            print("Error: Failed to write OBJ file")
            return
        
        print("=== Process completed successfully ===")
        print(f"OBJ file: {settings['output_path']}")
        print(f"MTL file: {os.path.splitext(settings['output_path'])[0]}.mtl")
        print(f"Texture image: {os.path.basename(os.path.splitext(settings['output_path'])[0])}.jpg")
        
        # Optionally show UV mapping visualization
        if settings.get('show_uv_mapping', False):
            plt.figure(figsize=(10, 5))
            
            plt.subplot(121)
            plt.imshow(image)
            plt.title('Original Image')
            plt.axis('off')
            
            plt.subplot(122)
            plt.scatter(u, v, c=vertices[:, 0], cmap='viridis', s=1)
            plt.title('UV Mapping (Color represents X position)')
            plt.xlabel('U (flipped STL X axis)')
            plt.ylabel('V (mirrored STL Z axis)')
            plt.axis('equal')
            plt.colorbar(label='X Position')
            
            plt.tight_layout()
            plt.show()
            
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()    