# -*- coding: utf-8 -*-
import cv2
import mediapipe as mp
import numpy as np
import os
import glob
from tqdm import tqdm

# ================================================================
# Configuration
# ================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# 1. Input video directory (where 1_record_dataset_videos.py saves videos)
INPUT_VIDEO_DIR = os.path.join(SCRIPT_DIR, '..', 'dataset')

# 2. Output directory (where MotionBERT training code expects data)
OUTPUT_NPY_DIR = os.path.join(SCRIPT_DIR, '..', 'MotionBERT_Data_48Points', 'train')

# ================================================================
# MediaPipe Setup
# ================================================================
mp_holistic = mp.solutions.holistic

# Pose (Arm) extraction indices based on the paper's specification
# MediaPipe Pose Landmarks: 
# 11: Left Shoulder, 12: Right Shoulder
# 13: Left Elbow,    14: Right Elbow
# 15: Left Wrist,    16: Right Wrist
ARM_LANDMARK_INDICES = [11, 12, 13, 14, 15, 16]

# ================================================================
# Functions
# ================================================================

def extract_48_points(frame, holistic_model):
    """
    Extracts 48 keypoints based on the paper's specification from a single frame.
    Feature Vector Organization:
    [0-5]:   Upper Body Arms (L/R Shoulders, Elbows, Wrists)
    [6-26]:  Left Hand (21 points)
    [27-47]: Right Hand (21 points)
    """
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = holistic_model.process(image_rgb)
    
    # Initialize array (48 points, 3D coordinates: X, Y, Z)
    frame_data = np.zeros((48, 3), dtype=np.float32)
    
    # 1. Upper Body Arms (Indices 0-5)
    if results.pose_landmarks:
        for i, idx in enumerate(ARM_LANDMARK_INDICES):
            lm = results.pose_landmarks.landmark[idx]
            frame_data[i] = [lm.x, lm.y, lm.z]
            
    # 2. Left Hand (Indices 6-26)
    if results.left_hand_landmarks:
        for i, lm in enumerate(results.left_hand_landmarks.landmark):
            frame_data[6 + i] = [lm.x, lm.y, lm.z]
            
    # 3. Right Hand (Indices 27-47)
    if results.right_hand_landmarks:
        for i, lm in enumerate(results.right_hand_landmarks.landmark):
            frame_data[27 + i] = [lm.x, lm.y, lm.z]
            
    return frame_data

def process_video(video_path, out_dir):
    """
    Reads a video, extracts every valid frame, and saves each as a .npy file.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False
        
    is_mov = video_path.lower().endswith('.mov')
    
    # Initialize MediaPipe Holistic model
    with mp_holistic.Holistic(
        static_image_mode=False, 
        model_complexity=1, 
        enable_segmentation=False, 
        refine_face_landmarks=False
    ) as holistic:
        
        saved_count = 0
        while True:
            ret, frame = cap.read()
            if not ret: 
                break
            
            # Rotate 180 degrees if it's a .mov file (often upside down from iOS)
            if is_mov: frame = cv2.rotate(frame, cv2.ROTATE_180)
            
            # Extract 48-point feature vector
            frame_data = extract_48_points(frame, holistic)
            
            # Save as sequentially numbered .npy files (e.g., 0001.npy, 0002.npy)
            save_path = os.path.join(out_dir, f"{saved_count+1:04d}.npy")
            np.save(save_path, frame_data)
            saved_count += 1
            
    cap.release()
    return True

def main():
    print(f"🔍 Searching for video files in: {INPUT_VIDEO_DIR}")
    
    all_files = []
    for ext in ['*.mp4', '*.mov']:
        all_files.extend(glob.glob(os.path.join(INPUT_VIDEO_DIR, '**', ext), recursive=True))
        
    if not all_files:
        print("❌ No videos found.")
        return
        
    print(f"🚀 Found {len(all_files)} videos. Extracting 48-point features...")
    
    for video_path in tqdm(all_files, desc="Processing Videos"):
        # Parse path to get word and sequence ID
        # Example: dataset/dance/0.mp4 -> word="dance", seq_id="0"
        norm_path = os.path.normpath(video_path)
        parts = norm_path.split(os.sep)
        try:
            seq_id = os.path.splitext(parts[-1])[0]
            word = parts[-2]
        except IndexError:
            continue
            
        # Target output directory: ../MotionBERT_Data_48Points/train/dance/0/
        out_seq_dir = os.path.join(OUTPUT_NPY_DIR, word, seq_id)
        os.makedirs(out_seq_dir, exist_ok=True)
        
        process_video(video_path, out_seq_dir)
        
    print("\n🎉 Feature extraction completed successfully!")
    print(f"📂 Output saved to: {OUTPUT_NPY_DIR}")

if __name__ == "__main__":
    main()