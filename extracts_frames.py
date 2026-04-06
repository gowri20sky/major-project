import cv2
import os

# --- Video file paths ---
videos = {
    "minor": r"C:\Users\rajsh\Desktop\RoadAccAlert\dataset\Minor_Road_Accident.mp4",
    "moderatet": r"C:\Users\rajsh\Desktop\RoadAccAlert\dataset\Moderate_Road_Accident.mp4",
    "severe": r"C:\Users\rajsh\Desktop\RoadAccAlert\dataset\Severe_Road_Accident.mp4",
    "normal": r"C:\Users\rajsh\Desktop\RoadAccAlert\dataset\Normal_Road.mp4"
}

# --- Output folder ---
output_dir = r"C:\Users\rajsh\Desktop\RoadAccAlert\dataset_frames"
os.makedirs(output_dir, exist_ok=True)


def extract_frames(label, video_path, frame_skip=5):
    """
    Extract frames from video and save into dataset_frames/label folder.
    frame_skip=5 means save 1 frame out of every 5 (reduces dataset size).
    """
    label_folder = os.path.join(output_dir, label)
    os.makedirs(label_folder, exist_ok=True)

    print(f"\nExtracting from: {video_path}")
    print(f"Saving to: {label_folder}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ ERROR: Cannot open {video_path}")
        return

    frame_count = 0
    saved = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % frame_skip == 0:
            frame_name = f"{label}_{saved:05d}.jpg"
            frame_path = os.path.join(label_folder, frame_name)
            cv2.imwrite(frame_path, frame)
            saved += 1

        frame_count += 1

    cap.release()
    print(f"✔ Done! Saved {saved} frames.")


# --- Process all videos ---
for label, path in videos.items():
    extract_frames(label, path)

print("\n🎉 All videos processed successfully!")
