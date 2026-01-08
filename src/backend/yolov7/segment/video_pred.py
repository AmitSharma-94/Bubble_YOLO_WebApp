"Use this script for generating video output comparison for diff YOLO models"

import cv2
import numpy as np

# Define font properties for titles
font = cv2.FONT_HERSHEY_SIMPLEX
font_scale = 1.0
font_thickness = 2
font_color = (255, 255, 255)  # White color

project_path = "/Users/tamyigit/Desktop/yolov7-u7/"
org_video_dir = "PlumeAnalysis"
video_file_name = "3_24cm.mp4"  # give the correct extension
video_name = video_file_name.split(".")[0]
# Define paths to your videos
video_paths = [ 
    f"{project_path}datasets/YOLOv5_dataset_bubble/videos/{org_video_dir}/{video_file_name}",
    f"{project_path}seg/runs/predict-seg/yolov7seg_from_pretrained_L_videos/{video_name}.mp4",
    f"{project_path}seg/runs/predict-seg/yolov7xseg_from_pretrained_L_videos/{video_name}.mp4", 
    f"{project_path}datasets/YOLOv5_dataset_bubble/videos/v5s/{video_name}.mp4",
    f"{project_path}datasets/YOLOv5_dataset_bubble/videos/v5m/{video_name}.mp4",
    f"{project_path}datasets/YOLOv5_dataset_bubble/videos/v5x/{video_name}.mp4",
]

# Define titles for each video (replace with desired titles)
video_titles = ["Original",
                "YOLOv7", 
                "YOLOv7x",
                "YOLOv5s", 
                "YOLOv5m", 
                "YOLOv5x"]

# Load videos and get properties
videos = []
width = None
height = None
fps = None
for path, title in zip(video_paths, video_titles):
  try:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
      print(f"Error opening video: {path}")
      continue  # Skip to the next video if opening fails
    videos.append(cap)
    ret, frame = cap.read()
    if ret:
      if width is None:
        width = frame.shape[1]
        height = frame.shape[0]
        fps = cap.get(cv2.CAP_PROP_FPS)
      # Calculate text size and position based on frame size
      text_size, _ = cv2.getTextSize(title, font, font_scale, font_thickness)
      text_x = (width - text_size[0]) // 2
      text_y = (height // 10) + text_size[1]  # Adjust position as needed
  except Exception as e:
    print(f"Error processing video {path}: {e}")

# Define output properties (ensure all videos have the same FPS)
output_width = 640
output_height = 640
fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # MP4 output format
if fps is None:
  # Handle case where no videos were opened successfully
  print("Error: No valid videos found to determine FPS")
  exit()
out = cv2.VideoWriter(f"{project_path}seg/runs/predict-seg/merged_{video_name}.mp4", fourcc, fps, (output_width * 3, output_height * 2))

# Process and write frames
while True:
  frames = []
  for i, (video, title) in enumerate(zip(videos, video_titles)):
    try:
      ret, frame = video.read()
      if not ret:
        break
      # Resize frame to 640x640
      frame = cv2.resize(frame, (output_width, output_height))

      # Add title text to the frame
      cv2.putText(frame, title, (text_x, text_y), font, font_scale, font_color, font_thickness)

      frames.append(frame)
    except Exception as e:
      print(f"Error reading frame from video: {e}")
      # Handle the error (e.g., continue processing other videos)
      frames.append(np.zeros_like(frame))  # Add a black frame if video fails

  # Check if all videos reached the end
  if len(frames) < 6:
    break

  # Create the combined frame
  combined_frame = np.zeros((output_height * 2, output_width * 3, 3), dtype=np.uint8)
  combined_frame[:output_height, :output_width] = frames[0]
  combined_frame[:output_height, output_width:output_width*2] = frames[1]
  combined_frame[:output_height, output_width*2:] = frames[2]
  combined_frame[output_height:, :output_width] = frames[3]
  combined_frame[output_height:, output_width:output_width*2] = frames[4]
  combined_frame[output_height:, output_width*2:] = frames[5]

  # Write the combined frame
  out.write(combined_frame)

# Release resources
for video in videos:
  video.release()
out.release()

print(f"Merged video: {project_path}seg/runs/predict-seg/merged_{video_name}.mp4")
