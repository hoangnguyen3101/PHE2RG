import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

def load_and_split_image(image_path):
    """Load image and split into channels"""
    image = cv.imread(image_path)
    RGB = cv.cvtColor(image, cv.COLOR_BGR2RGB)
    B, G, R = cv.split(image)
    return image, RGB, B, G, R

def load_mask(mask_path, grayscale=True):
    """Load mask image"""
    if grayscale:
        mask = cv.imread(mask_path, cv.IMREAD_GRAYSCALE)
    else:
        mask = cv.imread(mask_path)
    return mask

def display_channels(R, G, B, titles=['Distance Channel', 'T2 Channel', 'T1 Channel']):
    """Display image channels"""
    plt.figure(figsize=(15, 5))
    channels = [R, G, B]
    for i, (channel, title) in enumerate(zip(channels, titles)):
        plt.subplot(1, 3, i+1)
        plt.imshow(channel, cmap='gray')
        plt.title(title)
        plt.axis('off')
    plt.tight_layout()
    plt.show()

def create_composite_images(B, G, R, mask):
    """Create composite images from channels and mask"""
    zeros = np.zeros_like(B)
    mask[mask == 250] = 0

    # T1_T2_composite: [G, B, mask]
    composite_T1_T2 = cv.merge([G, R, mask])
    composite_T1_T2 = composite_T1_T2.astype('uint8')

    # T1_composite: [R, mask, 0]
    composite_T1 = cv.merge([R, mask, zeros])
    composite_T1 = composite_T1.astype('uint8')

    # T2_composite: [G, mask, 0]
    composite_T2 = cv.merge([G, mask, zeros])
    composite_T2 = composite_T2.astype('uint8')

    return composite_T1_T2, composite_T1, composite_T2

def display_combined_image(combined_image, title="Combined Image"):
    """Display combined image"""
    combined_gray = cv.cvtColor(combined_image, cv.COLOR_BGR2GRAY)
    plt.imshow(combined_gray, cmap='gray')
    plt.title(title)
    plt.axis('off')
    plt.show()