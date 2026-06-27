import cv2

def resize_to_480p(input_path, output_path):
    # Load the image
    img = cv2.imread(input_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {input_path}")

    h, w = img.shape[:2]
    target_height = 480
    scale = target_height / float(h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    # Resize using high-quality interpolation
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    cv2.imwrite(output_path, resized)

    print(f"Saved resized image ({new_w}x{new_h}) to {output_path}")

# Example usage
input_path = "/home/Downloads/terrain_friction_dataset/scenes/Wood/images/wood.jpg"
output_path = "/home/Downloads/terrain_friction_dataset/scenes/Wood/images/wood.jpg"
resize_to_480p(input_path, output_path)
