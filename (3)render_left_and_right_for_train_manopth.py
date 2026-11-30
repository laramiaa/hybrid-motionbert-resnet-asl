# -*- coding: utf-8 -*-
import pyvista as pv
import os
import numpy as np
import glob
from tqdm import tqdm

# ================================================================
# Configuration
# ================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# 1. Base input directory (Points to the ACR output folder containing .obj files)
INPUT_ROOT_DIR = os.path.join(SCRIPT_DIR, '..', 'acr_output')

# 2. Output directory for rendered 2D images
OUTPUT_ROOT_DIR = os.path.join(SCRIPT_DIR, '..', 'dataset_images')

# 3. Base Camera Position (Front view)
INITIAL_BASE_CAMERA_POSITION = [
    (-0.32, -0.10, 0.59),  # Camera location
    (0.00, 0.00, 0.00),    # Focal point (Look at)
    (0.00, 1.00, 0.00)     # View up vector
]

# 4. View Angles setup for Data Augmentation
# Elevation: Only front-facing (0 degrees)
ELEVATION_ANGLES = [0]

# Azimuth: 11 divisions from -90 to +90 degrees (18 degree intervals)
AZIMUTH_ANGLES = np.linspace(-90, 90, 11)

# ================================================================
# Functions
# ================================================================

def get_rotated_camera_position(base_pos, elevation, azimuth):
    """
    Calculates new camera position rotated from the base position
    """
    plotter = pv.Plotter(off_screen=True)
    plotter.camera_position = base_pos
    plotter.camera.elevation += elevation
    plotter.camera.azimuth += azimuth
    new_pos = plotter.camera_position
    plotter.close()
    return new_pos

def save_rotated_view(obj_path, image_path, camera_pos):
    """
    Renders the 3D object from the specified camera angle and saves it as a 2D image
    """
    try:
        os.makedirs(os.path.dirname(image_path), exist_ok=True)

        # Rendering window size (224x224 matches standard ResNet input)
        plotter = pv.Plotter(off_screen=True, window_size=[224, 224]) 
        
        mesh = pv.read(obj_path)
        # Move the mesh center to the origin (0,0,0)
        center = np.array(mesh.center)
        mesh.translate(-center, inplace=True)

        # Render settings (Skin color 'tan' on 'white' background)
        plotter.add_mesh(mesh, color='tan', smooth_shading=True)
        plotter.set_background('white') 

        # Apply camera position
        plotter.camera_position = camera_pos
        
        plotter.screenshot(image_path)
        plotter.close()
        return True
    except Exception as e:
        print(f"Error saving {image_path}: {e}")
        return False

def parse_path_info(obj_path):
    """ 
    Extracts word, video ID, side, and filename from the directory path 
    Expected path structure: ...\acr_output\word\id\obj\side\filename.obj
    """
    norm_path = os.path.normpath(obj_path)
    parts = norm_path.split(os.sep)
    try:
        filename = os.path.splitext(parts[-1])[0]
        side = parts[-2]      # left or right
        # parts[-3] is 'obj'
        video_id = parts[-4]  # 0, 1...
        word = parts[-5]      # again...
        return word, video_id, side, filename
    except IndexError:
        return None, None, None, None

# ================================================================
# Main Execution
# ================================================================
def main():
    print(f"🔍 Searching for .obj files in: {INPUT_ROOT_DIR} ...")
    
    # Recursive search for .obj files
    search_pattern = os.path.join(INPUT_ROOT_DIR, "**", "*.obj")
    obj_files = glob.glob(search_pattern, recursive=True)

    if not obj_files:
        print("❌ No .obj files found.")
        return

    total_images_to_generate = len(obj_files) * len(AZIMUTH_ANGLES)
    print(f"🚀 Found {len(obj_files)} files to process.")
    print(f"📸 Generating {len(AZIMUTH_ANGLES)} images per file (Total: {total_images_to_generate} images).")

    for obj_path in tqdm(obj_files, desc="Total Progress"):
        
        # 1. Parse path information
        word, video_id, side, filename = parse_path_info(obj_path)
        if word is None: continue

        # 2. Determine output folder structure
        # Example: ../dataset_images/again/0/left/
        save_dir = os.path.join(OUTPUT_ROOT_DIR, word, video_id, side)

        # 3. Loop through angles and render
        for ele in ELEVATION_ANGLES:
            for azi in AZIMUTH_ANGLES:
                
                # Calculate camera position
                new_cam_pos = get_rotated_camera_position(
                    INITIAL_BASE_CAMERA_POSITION, 
                    ele, 
                    azi
                )

                # Generate filename (e.g., 0001_left_azi+90.png)
                angle_str = f"{int(azi):+d}"
                save_name = f"{filename}_azi{angle_str}.png"
                save_path = os.path.join(save_dir, save_name)

                # Skip if already rendered
                if not os.path.exists(save_path):
                    save_rotated_view(obj_path, save_path, new_cam_pos)

    print("\n🎉 Rendering process completed successfully!")
    print(f"📂 Output saved to: {OUTPUT_ROOT_DIR}")

if __name__ == "__main__":
    main()