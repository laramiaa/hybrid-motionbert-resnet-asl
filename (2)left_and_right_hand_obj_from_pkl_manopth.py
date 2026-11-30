# -*- coding: utf-8 -*-
import numpy as np
import open3d as o3d
import os
import pickle
from tqdm import tqdm
import glob
import torch

# ================================================================
# Configuration
# ================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# 1. Base input directory (Points to the ACR output folder)
BASE_INPUT_DIR = os.path.join(SCRIPT_DIR, '..', 'acr_output')

# 2. Path to MANO models (Points to the manopth folder in the project root)
MANO_ROOT = os.path.join(SCRIPT_DIR, '..', 'manopth', 'mano', 'models')

# 3. Flip upside down (Set to True if meshes appear inverted in viewers like Blender)
FLIP_UPSIDE_DOWN = True

# ================================================================
# Load MANO Faces (Mesh topology)
# ================================================================
try:
    from manopth.manolayer import ManoLayer
    # Fetch faces using the right hand model (faces are shared between left and right)
    temp_layer = ManoLayer(mano_root=MANO_ROOT, side='right', use_pca=False, flat_hand_mean=True)
    MANO_FACES = temp_layer.th_faces.cpu().numpy()
    print("✅ MANO model loaded successfully (Faces extracted)")
except Exception as e:
    print(f"⚠️ Failed to load manopth: {e}")
    print("Continuing execution, but missing face data may cause errors.")
    MANO_FACES = None

# ================================================================
# Functions
# ================================================================

def save_obj(vertices, faces, output_path, flip=False):
    """ Saves vertices and faces as a wavefront .obj file """
    if faces is None: return

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    mesh.triangles = o3d.utility.Vector3iVector(faces)

    if flip:
        # Rotate 180 degrees around the X-axis
        R = mesh.get_rotation_matrix_from_xyz((np.pi, 0, 0))
        mesh.rotate(R, center=(0, 0, 0))

    mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(output_path, mesh)

def process_acr_pkl(pkl_path):
    print(f"\n📂 Processing: {pkl_path}")
    
    try:
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)
    except Exception as e:
        print(f"❌ Load Error: {e}")
        return

    base_dir = os.path.dirname(pkl_path)
    left_dir = os.path.join(base_dir, "obj", "left")
    right_dir = os.path.join(base_dir, "obj", "right")
    
    os.makedirs(left_dir, exist_ok=True)
    os.makedirs(right_dir, exist_ok=True)

    # Sort data keys (frame paths) to process sequentially
    sorted_keys = sorted(list(data.keys()))
    
    save_count = 0

    for img_path_key in tqdm(sorted_keys, desc="Frames"):
        
        # Values are stored as lists
        hands_list = data[img_path_key]
        
        if not isinstance(hands_list, list):
            continue

        # Extract frame number from filename (e.g., 0001.jpg -> 0001)
        frame_name = os.path.splitext(os.path.basename(img_path_key))[0]

        # Loop through each detected hand in the list
        for i, hand_data in enumerate(hands_list):
            if not isinstance(hand_data, dict):
                continue

            # Verify that vertex data exists
            if 'verts' not in hand_data:
                continue

            verts = hand_data['verts'] # numpy array
            
            # Hand type (0: Left, 1: Right)
            hand_type = hand_data.get('hand_type', -1)
            
            # --- Save Processing ---
            target_dir = None
            suffix = ""

            if hand_type == 0: # Left hand
                target_dir = left_dir
                suffix = "left"
            elif hand_type == 1: # Right hand
                target_dir = right_dir
                suffix = "right"
            else:
                continue # Unknown type

            # Filename format: 0001_left.obj
            save_name = f"{frame_name}_{suffix}.obj"
            
            # Fallback index naming if multiple identical hands are detected in the same frame
            if os.path.exists(os.path.join(target_dir, save_name)):
                save_name = f"{frame_name}_{suffix}_{i}.obj"

            save_path = os.path.join(target_dir, save_name)
            
            save_obj(verts, MANO_FACES, save_path, flip=FLIP_UPSIDE_DOWN)
            save_count += 1

    print(f"   -> Saved {save_count} .obj files.")

def main():
    pattern = os.path.join(BASE_INPUT_DIR, "**", "*.pkl")
    pkl_files = glob.glob(pattern, recursive=True)
    
    if not pkl_files:
        print(f"❌ No .pkl files found in: {BASE_INPUT_DIR}")
        return

    print(f"🚀 Converting {len(pkl_files)} .pkl files...")
    for pkl in pkl_files:
        process_acr_pkl(pkl)

    print("\n🎉 Conversion completed successfully!")

if __name__ == "__main__":
    main()