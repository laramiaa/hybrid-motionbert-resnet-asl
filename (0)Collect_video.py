# -*- coding: utf-8 -*-
import cv2
import os
import glob
import time

# ==========================================
# Configuration
# ==========================================
# Parent folder for saving videos (Points to the project root 'dataset' folder)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(SCRIPT_DIR, '..', 'dataset')

# Video resolution (Adjust based on your camera specifications)
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FPS = 30.0

def get_next_video_number(folder_path):
    """
    Checks existing files in the folder and returns the next sequential number.
    Example: If 0.mp4 and 1.mp4 exist, it returns 2.
    """
    if not os.path.exists(folder_path):
        return 0
    
    # List all .mp4 files
    files = glob.glob(os.path.join(folder_path, "*.mp4"))
    if not files:
        return 0
    
    # Extract numerical filenames and find the maximum value
    numbers = []
    for f in files:
        basename = os.path.basename(f)
        name_without_ext = os.path.splitext(basename)[0]
        if name_without_ext.isdigit():
            numbers.append(int(name_without_ext))
    
    if not numbers:
        return 0
    
    return max(numbers) + 1

def main():
    # Initialize camera (done once outside the loop)
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    # === Word Selection Loop ===
    while True:
        # Close windows while waiting for input to keep console focused
        cv2.destroyAllWindows()
        print("\n" + "="*50)
        action_name = input("Enter the word (label) to save\n(Press 'q' or leave empty to quit, or just Enter to keep current): ").strip()
        
        # Exit on 'q' or empty input
        if not action_name or action_name.lower() == 'q':
            print("Exiting program.")
            break

        # 2. Prepare destination folder
        save_folder = os.path.join(DATA_PATH, action_name)
        os.makedirs(save_folder, exist_ok=True)
        
        # 3. Get the next sequence number
        video_count = get_next_video_number(save_folder)
        print(f"--------------------------------------------------")
        print(f" Label: {action_name}")
        print(f" Save path: {save_folder}")
        print(f" Starting from file: {video_count}.mp4")
        print(f"--------------------------------------------------")

        # Initialize recording variables
        writer = None
        is_recording = False
        is_countdown = False 
        countdown_start_time = 0
        
        status_msg = "Ready"
        last_saved_file = None

        # === Recording Loop ===
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read from camera.")
                return # Exit completely on camera error

            # Flip frame horizontally for a mirror-like view
            display_frame = cv2.flip(frame, 1)

            # ------------------------------------------------
            # Countdown Processing
            # ------------------------------------------------
            if is_countdown:
                elapsed_time = time.time() - countdown_start_time
                remaining_time = 3 - int(elapsed_time)
                
                if remaining_time > 0:
                    text = str(remaining_time)
                    font_scale = 5
                    thickness = 10
                    text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
                    text_x = (FRAME_WIDTH - text_size[0]) // 2
                    text_y = (FRAME_HEIGHT + text_size[1]) // 2
                    
                    cv2.putText(display_frame, text, (text_x, text_y), 
                                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 255), thickness)
                    status_msg = f"Starting in {remaining_time}..."
                else:
                    is_countdown = False
                    is_recording = True
                    
                    # Start recording
                    save_path = os.path.join(save_folder, f"{video_count}.mp4")
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    writer = cv2.VideoWriter(save_path, fourcc, FPS, (FRAME_WIDTH, FRAME_HEIGHT))
                    status_msg = f"Recording {video_count}.mp4..."
                    print(f"Start recording: {save_path}")

            # ------------------------------------------------
            # Recording Processing
            # ------------------------------------------------
            elif is_recording:
                if writer is not None:
                    writer.write(frame)
                
                cv2.circle(display_frame, (30, 30), 15, (0, 0, 255), -1)
                cv2.putText(display_frame, "REC", (55, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            else:
                # Standby display
                cv2.putText(display_frame, f"Label: {action_name}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                cv2.putText(display_frame, f"Next: {video_count}.mp4", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # Status message
            cv2.putText(display_frame, f"Status: {status_msg}", (10, FRAME_HEIGHT - 20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            # Controls description
            cv2.putText(display_frame, "[SPACE]:Rec [e]:Undo [c]:Change Word [q]:Quit", (10, FRAME_HEIGHT - 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            cv2.imshow('Video Collector', display_frame)

            # ------------------------------------------------
            # Key controls
            # ------------------------------------------------
            key = cv2.waitKey(1) & 0xFF

            # [SPACE] Start recording (countdown) / Stop
            if key == 32: 
                if not is_recording and not is_countdown:
                    is_countdown = True
                    countdown_start_time = time.time()
                    status_msg = "Countdown started..."
                elif is_recording:
                    if writer is not None:
                        writer.release()
                        writer = None
                    is_recording = False
                    last_saved_file = os.path.join(save_folder, f"{video_count}.mp4")
                    status_msg = f"Saved {video_count}.mp4"
                    print(f"Saved: {last_saved_file}")
                    video_count += 1
                elif is_countdown:
                    is_countdown = False
                    status_msg = "Countdown cancelled"
                    print("Recording cancelled.")

            # [e] Undo (Delete last saved file)
            elif key == ord('e'):
                if is_recording or is_countdown:
                    status_msg = "Stop recording first!"
                elif last_saved_file and os.path.exists(last_saved_file):
                    try:
                        os.remove(last_saved_file)
                        print(f"Deleted: {last_saved_file}")
                        video_count -= 1
                        status_msg = f"Deleted {video_count}.mp4"
                        last_saved_file = None 
                    except Exception as e:
                        print(f"Delete failed: {e}")
                else:
                    status_msg = "Nothing to delete."

            # [c] Change word
            elif key == ord('c'):
                if is_recording or is_countdown:
                    status_msg = "Stop recording before changing word!"
                else:
                    print("Returning to word selection...")
                    break # Break recording loop, return to word selection

            # [q] Quit completely
            elif key == ord('q'):
                cap.release()
                cv2.destroyAllWindows()
                print("Exited.")
                return

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()