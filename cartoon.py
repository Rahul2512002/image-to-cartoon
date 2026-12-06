import cv2
import numpy as np
from matplotlib import pyplot as plt

def cartoonize_image(image_path, output_path="cartoon_output.jpg"):
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not read image from {image_path}")
        return None
    
    max_dim = 1000 
    h, w = img.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)))

    color = img.copy()
    for _ in range(4): 
        color = cv2.bilateralFilter(color, d=9, sigmaColor=100, sigmaSpace=100)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.medianBlur(gray, 5)
    
    edges = cv2.adaptiveThreshold(
        gray_blur, 255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        blockSize=9,  
        C=7           
    )
    
    kernel = np.ones((2, 2), np.uint8)
    edges = cv2.morphologyEx(edges, cv2.MORPH_OPEN, kernel)

    data = color.reshape((-1, 3)).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    
    K = 14 
    _, labels, centers = cv2.kmeans(data, K, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
    
    centers = np.uint8(centers)
    quantized = centers[labels.flatten()].reshape(color.shape)

    cartoon = cv2.bitwise_and(quantized, quantized, mask=edges)

    cv2.imwrite(output_path, cartoon)
    print(f"Cartoon image saved to: {output_path}")
    
    return img, cartoon

def show_comparison(original, cartoon):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    axes[0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Original Image", fontsize=14)
    axes[0].axis('off')
    
    axes[1].imshow(cv2.cvtColor(cartoon, cv2.COLOR_BGR2RGB))
    axes[1].set_title("Perfect Comic Effect", fontsize=14)
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    input_image = "your_image.jpg"   # <-- change to your image
    output_image = "cartoon_output.jpg"
    
    result = cartoonize_image(input_image, output_image)
    if result is not None:
        original, cartoon = result
        show_comparison(original, cartoon)