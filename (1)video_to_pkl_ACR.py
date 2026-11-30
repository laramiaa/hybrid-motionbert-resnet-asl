# -*- coding: utf-8 -*-
import os

# --- OpenMP Error Workaround ---
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import cv2
import subprocess
import time
import glob
import shutil
import torch
import numpy as np

# ================================================================
# Configuration
# ================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# 1. Input video directory (Scans all subdirectories)
INPUT_VIDEO_DIR = os.path.join(SCRIPT_DIR, '..', 'dataset')

# 2. Output base directory for ACR results
BASE_OUTPUT_DIR = os.path.join(SCRIPT_DIR, '..', 'acr_output')

# 3. ACR project root directory (Where acr module is located)
ACR_PROJECT_PATH = os.path.join(SCRIPT_DIR, '..')

# 4. Target number of frames to extract
TARGET_FRAME_COUNT = 60

# ================================================================
# Functions
# ================================================================

def check_gpu():
    print("="*60)
    if torch.cuda.is_available():
        print(f"✅ GPU ACTIVE: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠️ NO GPU FOUND (Running on CPU - will be slow)")
    print("="*60)

def extract_keyframes_fixed(video_path, output_image_dir, target_count=60):
    """ Extracts a fixed number of frames evenly from the video and saves them to the raw folder """
    if not os.path.exists(video_path): return False
    
    try:
        os.makedirs(output_image_dir, exist_ok=True)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened(): return False
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Calculate evenly spaced indices
        if total_frames <= target_count:
            indices = list(range(total_frames))
        else:
            indices = np.linspace(0, total_frames - 1, target_count, dtype=int)
            indices = sorted(list(set(indices)))

        is_mov = video_path.lower().endswith('.mov')
        saved_count = 0
        
        for i in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, frame = cap.read()
            if not ret: continue
            
            # Rotate 180 degrees if it's a .mov file (often upside down from iPhones)
            if is_mov: frame = cv2.rotate(frame, cv2.ROTATE_180)
            
            # Save as 0001.jpg format
            save_path = os.path.join(output_image_dir, f"{saved_count+1:04d}.jpg")
            cv2.imwrite(save_path, frame)
            saved_count += 1
            
        cap.release()
        return True
    except Exception as e:
        print(f"❌ Extraction Error: {e}")
        return False

def run_acr_command_line(input_dir, output_dir, project_root):
    """ 
    Executes the ACR reconstruction command line 
    """
    print(f"   Running ACR on: ...\\{os.path.basename(os.path.dirname(input_dir))}\\{os.path.basename(input_dir)} ...")

    command = [
        "python", "-m", "acr.main",
        "--demo_mode", "folder",
        "-t",
        "--inputs", input_dir,
        "--output_dir", output_dir,
        "--save_visualization_on_img"
    ]

    try:
        env = os.environ.copy()
        env['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

        subprocess.run(
            command, 
            cwd=project_root, 
            check=True,
            capture_output=True, 
            text=True, 
            encoding='utf-8', 
            env=env
        )
        print("   ✅ ACR Processing Completed")
        return True

    except subprocess.CalledProcessError as e:
        print(f"   ❌ ACR Execution Failed (Code {e.returncode})")
        if e.stderr:
            print(f"   [Error Log]: {e.stderr[-300:]}")
        return False

def main():
    check_gpu()

    # Get video list (Search all subdirectories)
    print("📂 Searching for video files...")
    all_files = []
    for ext in ['*.mp4', '*.mov']:
        all_files.extend(glob.glob(os.path.join(INPUT_VIDEO_DIR, '**', ext), recursive=True))
    
    unique_files = sorted(list(set([os.path.normpath(f) for f in all_files])))
    total = len(unique_files)
    
    if total == 0:
        print(f"❌ No videos found in: {INPUT_VIDEO_DIR}")
        return

    print(f"🚀 Processing a total of {total} videos...\n")

    for i, video_path in enumerate(unique_files, 1):
        # Extract filename (e.g., 0.mp4 -> 0)
        video_filename = os.path.splitext(os.path.basename(video_path))[0]
        
        # Get relative path to maintain directory structure
        # Example: INPUT_VIDEO_DIR="dataset", video_path="dataset\dance\0.mp4"
        # relative_path = "dance\0.mp4"
        relative_path = os.path.relpath(video_path, INPUT_VIDEO_DIR)
        
        # Remove extension to create folder structure (e.g., "dance\0")
        path_structure = os.path.splitext(relative_path)[0]

        print(f"[{i}/{total}] Processing: {relative_path} {'-'*20}")

        # Folder Setup
        # Example: ../acr_output/dance/0/
        base_dir = os.path.join(BASE_OUTPUT_DIR, path_structure)
        raw_dir = os.path.join(base_dir, "raw") # Input for ACR
        vis_dir = os.path.join(base_dir, "vis") # Output from ACR
        
        # 1. Frame Extraction
        if extract_keyframes_fixed(video_path, raw_dir, TARGET_FRAME_COUNT):
            
            os.makedirs(vis_dir, exist_ok=True)

            # 2. Run ACR Command
            if run_acr_command_line(raw_dir, vis_dir, ACR_PROJECT_PATH):
                
                # 3. Organize generated .pkl files
                generated_pkls = glob.glob(os.path.join(vis_dir, "*.pkl"))
                
                if generated_pkls:
                    for pkl in generated_pkls:
                        # Rename pkl to match video name (e.g., 0.pkl)
                        new_name = f"{video_filename}.pkl"
                        dest_path = os.path.join(base_dir, new_name)
                        
                        shutil.move(pkl, dest_path)
                        print(f"   📦 PKL Saved: {new_name}")
                else:
                    print("   ⚠️ No .pkl file was generated by ACR.")
        else:
            print("   ⚠️ Skipped due to frame extraction failure.")

    print("\n🎉 All video processing completed successfully!")

if __name__ == "__main__":
    main()