import cv2
import os

def save_first_frame(video_path, output_folder, output_name="00.png"):
    # Open the video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Cannot open video {video_path}")
        return
    
    # Read the first frame
    ret, frame = cap.read()
    if not ret:
        print("Error: Cannot read frame from video.")
        return

    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)

    # Construct output path
    output_path = os.path.join(output_folder, output_name)

    # Save frame as PNG
    cv2.imwrite(output_path, frame)
    print(f"✅ First frame saved as {output_path}")

    # Release video capture
    cap.release()

# Example usage
for obj_num in range(11, 31):
    video_path = f"/home/Downloads/videos/cloth{obj_num:04d}_wind1.mp4"
    output_folder = f"/home/Downloads/cloth_10/scenes/cloth_{obj_num:02d}/images"
    print(video_path, output_folder)
    save_first_frame(video_path, output_folder)
