import argparse
import numpy as np
from PIL import Image
import json
import os

def read_obj(obj_path):
    """
    Read OBJ file and extract vertices, texture coordinates, faces, and vertex colors.
    """
    print(f"Reading OBJ file: {obj_path}")
    vertices = []
    texture_coords = []
    faces = []
    vertex_colors = []
    
    with open(obj_path, 'r') as f:
        lines = f.readlines()
        total_lines = len(lines)
        for i, line in enumerate(lines):
            if i % 100000 == 0 and i > 0:
                print(f"  Processing line {i}/{total_lines}")
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            
            parts = line.split()
            prefix = parts[0]
            
            if prefix == 'v':
                vertex = [float(x) for x in parts[1:4]]
                vertices.append(vertex)
                if len(parts) >= 7:
                    color = [float(x) for x in parts[4:7]]
                    vertex_colors.append(color)
                else:
                    vertex_colors.append([1.0, 1.0, 1.0])
            elif prefix == 'vt':
                tex_coord = [float(x) for x in parts[1:3]]
                texture_coords.append(tex_coord)
            elif prefix == 'f':
                face = []
                for vertex_data in parts[1:]:
                    indices = vertex_data.split('/')
                    vertex_idx = int(indices[0]) - 1
                    tex_idx = int(indices[1]) - 1 if len(indices) > 1 and indices[1] else -1
                    face.append((vertex_idx, tex_idx))
                faces.append(face)
    
    print(f"  OBJ file read complete: {len(vertices)} vertices, {len(texture_coords)} texture coords, {len(faces)} faces")
    return {
        'vertices': np.array(vertices, dtype=np.float32),
        'texture_coords': np.array(texture_coords, dtype=np.float32),
        'faces': faces,
        'vertex_colors': np.array(vertex_colors, dtype=np.float32)
    }

def read_mtl(mtl_path):
    """
    Read MTL file and extract material definitions.
    """
    print(f"Reading MTL file: {mtl_path}")
    materials = {}
    current_material = None
    
    if not os.path.exists(mtl_path):
        print(f"  Warning: MTL file not found, using default material")
        return {'default': {'Kd': [1.0, 1.0, 1.0], 'map_Kd': None}}
    
    with open(mtl_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            
            parts = line.split()
            prefix = parts[0]
            
            if prefix == 'newmtl':
                material_name = parts[1]
                current_material = {
                    'name': material_name,
                    'Kd': [1.0, 1.0, 1.0],
                    'map_Kd': None
                }
                materials[material_name] = current_material
            elif current_material:
                if prefix == 'Kd':
                    current_material['Kd'] = [float(x) for x in parts[1:4]]
                elif prefix == 'map_Kd':
                    current_material['map_Kd'] = parts[1]
    
    print(f"  MTL file read complete: {len(materials)} materials found")
    return materials

def apply_texture(obj_data, materials, texture_path):
    """
    Apply texture to OBJ vertices based on UV coordinates and material definitions.
    """
    print(f"Applying texture: {texture_path}")
    
    # Check if texture file exists
    if not os.path.exists(texture_path):
        print(f"  Error: Texture file not found at {texture_path}")
        return obj_data
    
    # Check if the file is a PNG and convert to JPG if necessary
    temp_jpg_path = None
    if texture_path.lower().endswith('.png'):
        try:
            temp_jpg_path = texture_path.rsplit('.', 1)[0] + '_temp.jpg'
            print(f"  Converting PNG to JPG: {temp_jpg_path}")
            
            with Image.open(texture_path) as img:
                # Convert RGBA to RGB by removing alpha channel
                if img.mode == 'RGBA':
                    background = Image.new('RGB', img.size, (255, 255, 255))
                    background.paste(img, mask=img.split()[3])
                    img = background
                img.save(temp_jpg_path, 'JPEG', quality=95)
            
            texture_image = Image.open(temp_jpg_path).convert('RGB')
        except Exception as e:
            print(f"  Error converting PNG to JPG: {str(e)}. Using original PNG.")
            texture_image = Image.open(texture_path).convert('RGB')
    else:
        texture_image = Image.open(texture_path).convert('RGB')
    
    width, height = texture_image.size
    print(f"  Texture loaded: {width}x{height} pixels, mode={texture_image.mode}")
    
    # Precompute some commonly used values for performance
    width_minus_1 = width - 1
    height_minus_1 = height - 1
    
    total_faces = len(obj_data['faces'])
    colored_vertices = 0
    
    # Track statistics for debugging
    color_stats = {
        'black_pixels': 0,
        'total_pixels': 0,
        'material_applied': 0,
        'default_material': 0,
        'texture_black': 0
    }
    
    # DEBUG: Create a small test image to verify texture sampling
    test_image_size = 100
    test_image = Image.new('RGB', (test_image_size, test_image_size), (255, 255, 255))
    
    for i, face in enumerate(obj_data['faces']):
        if i % 100000 == 0 and i > 0:
            print(f"  Processing face {i}/{total_faces}")
            
            # Save test image periodically for debugging
            if i == 1000:
                test_image_path = texture_path.rsplit('.', 1)[0] + '_test.jpg'
                test_image.save(test_image_path)
                print(f"  Saved test image to {test_image_path}")
                
        for vertex_idx, tex_idx in face:
            if tex_idx >= 0:
                u, v = obj_data['texture_coords'][tex_idx]
                
                # More sophisticated handling of out-of-range UVs
                if u < 0 or u > 1 or v < 0 or v > 1:
                    u = u % 1.0
                    v = v % 1.0
                    print(f"    Warning: UV coordinate out of range ({u:.4f}, {v:.4f}), normalized using modulo")
                
                x = int(u * width_minus_1)
                y = int((1 - v) * height_minus_1)
                
                try:
                    pixel = texture_image.getpixel((x, y))
                    
                    # Handle different image modes
                    if texture_image.mode == 'RGB':
                        r, g, b = pixel
                    elif texture_image.mode == 'RGBA':
                        r, g, b, a = pixel
                        if a < 10:
                            print(f"    Warning: Fully transparent pixel at ({x},{y})")
                            continue
                    elif texture_image.mode == 'L':
                        r = g = b = pixel
                    else:
                        print(f"    Warning: Unsupported texture mode {texture_image.mode}, using default color")
                        continue
                    
                    texture_color = [r / 255.0, g / 255.0, b / 255.0]
                    
                    # Check if the texture color itself is black
                    if all(c < 0.01 for c in texture_color):
                        color_stats['texture_black'] += 1
                    
                    # Apply material color
                    material_color = [1.0, 1.0, 1.0]  # Default white material
                    material_applied = False
                    
                    if 'material' in obj_data and obj_data['material'] in materials:
                        material = materials[obj_data['material']]
                        material_color = material['Kd']
                        material_applied = True
                        color_stats['material_applied'] += 1
                    else:
                        color_stats['default_material'] += 1
                    
                    # Calculate final color
                    final_color = [
                        texture_color[0] * material_color[0],
                        texture_color[1] * material_color[1],
                        texture_color[2] * material_color[2]
                    ]
                    
                    # DEBUG: Create a visualization of sampled pixels
                    test_x = int(u * test_image_size)
                    test_y = int(v * test_image_size)
                    test_image.putpixel((test_x, test_y), (
                        int(final_color[0] * 255),
                        int(final_color[1] * 255),
                        int(final_color[2] * 255)
                    ))
                    
                    # Update statistics
                    color_stats['total_pixels'] += 1
                    if all(c < 0.01 for c in final_color):
                        color_stats['black_pixels'] += 1
                    
                    # Set vertex color
                    obj_data['vertex_colors'][vertex_idx] = final_color
                    colored_vertices += 1
                
                except Exception as e:
                    print(f"    Error getting pixel at ({x},{y}): {str(e)}")
                    obj_data['vertex_colors'][vertex_idx] = [1.0, 0.0, 1.0]  # Mark errors with purple
            else:
                # No texture coordinate, use default color
                obj_data['vertex_colors'][vertex_idx] = [1.0, 1.0, 0.0]  # Yellow for no texture data
    
    # Save final test image
    test_image_path = texture_path.rsplit('.', 1)[0] + '_test_final.jpg'
    test_image.save(test_image_path)
    print(f"  Saved final test image to {test_image_path}")
    
    # Print detailed color statistics
    print(f"  Texture application complete. Colored {colored_vertices}/{len(obj_data['vertices'])} vertices")
    print(f"  Color statistics:")
    print(f"    Total pixels processed: {color_stats['total_pixels']}")
    print(f"    Black pixels: {color_stats['black_pixels']} ({color_stats['black_pixels']/max(1, color_stats['total_pixels'])*100:.2f}%)")
    print(f"    Texture black pixels: {color_stats['texture_black']} ({color_stats['texture_black']/max(1, color_stats['total_pixels'])*100:.2f}%)")
    print(f"    Material applied: {color_stats['material_applied']} times")
    print(f"    Default material used: {color_stats['default_material']} times")
    
    # Verify that a significant number of vertices were colored
    non_black_vertices = np.sum(np.any(obj_data['vertex_colors'] > [0.1, 0.1, 0.1], axis=1))
    if non_black_vertices < len(obj_data['vertices']) * 0.1:
        print("  Warning: Less than 10% of vertices have non-black colors. Possible texture or material issue.")
    
    # Clean up temporary file
    if temp_jpg_path and os.path.exists(temp_jpg_path):
        try:
            os.remove(temp_jpg_path)
            print(f"  Deleted temporary JPG file: {temp_jpg_path}")
        except Exception as e:
            print(f"  Warning: Failed to delete temporary JPG file: {str(e)}")
    
    return obj_data

def write_obj_with_colors(obj_data, output_path, config):
    """
    Write OBJ file with vertex colors or MTL material references.
    """
    print(f"Writing output OBJ file: {output_path}")
    
    use_mtl = config.get('use_mtl', False)
    mtl_path = None
    
    with open(output_path, 'w') as f:
        # Write MTL reference if enabled
        if use_mtl:
            mtl_filename = os.path.basename(output_path).rsplit('.', 1)[0] + '.mtl'
            f.write(f"mtllib {mtl_filename}\n")
            f.write(f"usemtl {config.get('material_name', 'default_material')}\n")
            mtl_path = os.path.join(os.path.dirname(output_path), mtl_filename)
        
        # Write vertices
        for vertex, color in zip(obj_data['vertices'], obj_data['vertex_colors']):
            if use_mtl:
                # Standard vertex format (no colors, rely on MTL)
                f.write(f"v {vertex[0]:.6f} {vertex[1]:.6f} {vertex[2]:.6f}\n")
            else:
                # Non-standard format with vertex colors
                f.write(f"v {vertex[0]:.6f} {vertex[1]:.6f} {vertex[2]:.6f} {color[0]:.6f} {color[1]:.6f} {color[2]:.6f}\n")
        
        # Write texture coordinates
        for tex_coord in obj_data['texture_coords']:
            f.write(f"vt {tex_coord[0]:.6f} {tex_coord[1]:.6f}\n")
        
        # Write faces
        for face in obj_data['faces']:
            face_data = []
            for vertex_idx, tex_idx in face:
                if tex_idx >= 0:
                    face_data.append(f"{vertex_idx + 1}/{tex_idx + 1}")
                else:
                    face_data.append(f"{vertex_idx + 1}")
            f.write(f"f {' '.join(face_data)}\n")
    
    # Generate MTL file if enabled
    if use_mtl and mtl_path:
        write_mtl_file(obj_data, mtl_path, config)
    
    file_size = os.path.getsize(output_path) / (1024 * 1024)
    print(f"  OBJ file written successfully. Size: {file_size:.2f} MB")
    
    if use_mtl:
        print(f"  MTL file generated: {mtl_path}")

def write_mtl_file(obj_data, mtl_path, config):
    """
    Generate MTL material file with texture information.
    """
    print(f"Generating MTL file: {mtl_path}")
    
    material_name = config.get('material_name', 'default_material')
    texture_file = os.path.basename(config.get('texture_path', ''))
    
    with open(mtl_path, 'w') as f:
        f.write(f"# Material file generated by OBJ Vertex Shader\n")
        f.write(f"newmtl {material_name}\n")
        
        # Set material properties
        f.write(f"Ns {config.get('specular_exponent', 100.0):.2f}\n")  # Specular exponent
        f.write(f"Ka {config.get('ambient_color', [1.0, 1.0, 1.0])[0]:.6f} {config.get('ambient_color', [1.0, 1.0, 1.0])[1]:.6f} {config.get('ambient_color', [1.0, 1.0, 1.0])[2]:.6f}\n")  # Ambient color
        f.write(f"Kd {config.get('diffuse_color', [1.0, 1.0, 1.0])[0]:.6f} {config.get('diffuse_color', [1.0, 1.0, 1.0])[1]:.6f} {config.get('diffuse_color', [1.0, 1.0, 1.0])[2]:.6f}\n")  # Diffuse color
        f.write(f"Ks {config.get('specular_color', [0.5, 0.5, 0.5])[0]:.6f} {config.get('specular_color', [0.5, 0.5, 0.5])[1]:.6f} {config.get('specular_color', [0.5, 0.5, 0.5])[2]:.6f}\n")  # Specular color
        f.write(f"d {config.get('alpha', 1.0):.6f}\n")  # Alpha (transparency)
        f.write(f"illum {config.get('illumination_model', 2)}\n")  # Illumination model
        
        # Add texture mapping
        if texture_file:
            f.write(f"map_Kd {texture_file}\n")  # Diffuse texture map
            # Optional: Add more texture maps (normal map, specular map, etc.)
            # f.write(f"map_Bump {texture_file}\n")
            # f.write(f"map_Ks {texture_file}\n")
    
    print(f"  MTL file written successfully")

def load_config(config_path):
    """
    Load configuration from JSON file.
    """
    print(f"Loading configuration from: {config_path}")
    try:
        with open(config_path, 'r') as f:
            config = json.load(f)
            print("  Configuration loaded successfully")
            for key, value in config.items():
                print(f"    {key}: {value}")
            return config
    except Exception as e:
        print(f"  Error loading config file: {str(e)}")
        return None

def create_debug_obj(debug_path):
    """
    Create a debug OBJ file with colored vertices for testing.
    """
    print(f"Creating debug OBJ file: {debug_path}")
    
    with open(debug_path, 'w') as f:
        # Write 4 colored vertices (red, green, blue, white)
        f.write("v 0.0 0.0 0.0 1.0 0.0 0.0\n")  # Red
        f.write("v 1.0 0.0 0.0 0.0 1.0 0.0\n")  # Green
        f.write("v 1.0 1.0 0.0 0.0 0.0 1.0\n")  # Blue
        f.write("v 0.0 1.0 0.0 1.0 1.0 1.0\n")  # White
        
        # Write texture coordinates (optional)
        f.write("vt 0.0 0.0\n")
        f.write("vt 1.0 0.0\n")
        f.write("vt 1.0 1.0\n")
        f.write("vt 0.0 1.0\n")
        
        # Write a quad face
        f.write("f 1/1 2/2 3/3 4/4\n")
    
    print(f"  Debug OBJ file created. Open this file to check if colors display correctly.")

def main():
    """
    Main function to process OBJ file with texture and generate output.
    """
    parser = argparse.ArgumentParser(description='OBJ File Vertex Shader')
    parser.add_argument('--config', required=True, help='Path to configuration file')
    args = parser.parse_args()
    
    config = load_config(args.config)
    if not config:
        print("Aborting due to configuration error")
        return
    
    try:
        print("\n===== Starting OBJ Vertex Shader =====")
        
        obj_data = read_obj(config['obj_path'])
        
        materials = read_mtl(config['mtl_path'])
        
        obj_data = apply_texture(obj_data, materials, config['texture_path'])
        
        # # Create debug OBJ for testing
        # debug_path = config['output_path'].rsplit('.', 1)[0] + '_debug.obj'
        # create_debug_obj(debug_path)
        
        # Write final OBJ with colors or MTL
        write_obj_with_colors(obj_data, config['output_path'], config)
        
        print("\n===== Processing Complete =====")
        print(f"Successfully processed and output to: {config['output_path']}")
        # print(f"Debug OBJ created: {debug_path}")
        
    except Exception as e:
        print(f"\n===== Processing Failed =====")
        print(f"An error occurred during processing: {str(e)}")

if __name__ == "__main__":
    main()