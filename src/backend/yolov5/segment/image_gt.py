


import cv2
import numpy as np
import os

def read_yolov5_mask_from_txt(mask_path, image_shape):
    mask = np.zeros(image_shape, dtype=np.uint8)
    with open(mask_path, 'r') as file:
        lines = file.readlines()
    
    for line in lines:
        parts = line.strip().split()
        class_id = int(parts[0])
        polygon_points = list(map(float, parts[5:]))
        polygon_points = np.array(polygon_points, dtype=np.float32).reshape(-1, 2)
        
        # Scale normalized coordinates to image size
        polygon_points[:, 0] *= image_shape[1]  # x coordinates
        polygon_points[:, 1] *= image_shape[0]  # y coordinates
        
        # Draw the polygon on the mask
        polygon_points = polygon_points.astype(np.int32)
        cv2.fillPoly(mask, [polygon_points], color=(255))
    
    return mask

def apply_segmentation_mask(image_path, mask_path, output_path, alpha=0.5):
    # Read the image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error reading image {image_path}")
        return
    
    # Read the mask from the text file
    mask = read_yolov5_mask_from_txt(mask_path, image.shape[:2])
    
    # Create a color mask
    color_mask = np.zeros_like(image)
    color_mask[mask > 0] = [0, 255, 0]  # Green color for the mask
    
    # Blend the image and the mask
    blended = cv2.addWeighted(image, 1 - alpha, color_mask, alpha, 0)
    
    # Save the result
    cv2.imwrite(output_path, blended)
    print(f"Saved annotated image to {output_path}")

# Example usage
image_dir = 'gt_images/images/'
mask_dir = 'gt_images/labels/'
output_dir = 'gt_images/output/'

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

for filename in os.listdir(image_dir):
    if filename.endswith('.jpg') or filename.endswith('.png'):
        image_path = os.path.join(image_dir, filename)
        mask_path = os.path.join(mask_dir, os.path.splitext(filename)[0] + '.txt')
        output_path = os.path.join(output_dir, filename)
        
        if os.path.exists(mask_path):
            apply_segmentation_mask(image_path, mask_path, output_path)
