# for Zelin's convenience
import os
import os.path as osp
import torch, torchvision
import random
import numpy as np
from tqdm import tqdm
from PIL import Image, ImageDraw, ImageFont
import torch.nn as nn
from utils.misc import create_npz_from_sample_folder
from utils.data import normalize_01_into_pm1
from torchvision.transforms import InterpolationMode, transforms


# Combine images horizontally with labels under each image
def merge_images_sequences_with_labels(image_sequences, labels_sequences, output_path, vertical_space=10, font_path=None, font_size=20):
    """
    Merge multiple sequences of images with labels under each image. Each sequence is arranged horizontally,
    and sequences are stacked vertically with a specified vertical space between rows.

    :param image_sequences: A list of image sequences. Each sequence is a list of image file paths.
    :param labels_sequences: A list of labels sequences. Each sequence corresponds to the labels for the images.
    :param output_path: The file path to save the output image.
    :param vertical_space: The amount of space (in pixels) between rows.
    :param font_path: The file path to the font file to use for labels (optional).
    :param font_size: The font size for labels.
    """
    if font_path:
        font = ImageFont.truetype(font_path, font_size)
    else:
        font = ImageFont.load_default(size=font_size)

    rows = []
    
    # Process each sequence
    for image_paths, labels in zip(image_sequences, labels_sequences):
        images = [Image.open(img_path) for img_path in image_paths]
        widths, heights = zip(*(img.size for img in images))
        
        # Create labels and measure their sizes
        label_heights = []
        labeled_images = []
        for img, label in zip(images, labels):
            label_img = Image.new('RGB', (img.width, font_size + 10), (255, 255, 255))  # Create an image for the label
            draw = ImageDraw.Draw(label_img)
            bbox = draw.textbbox((0, 0), label, font=font)
            text_width = bbox[2] - bbox[0]
            text_x = (img.width - text_width) // 2
            draw.text((text_x, 5), label, font=font, fill="black")  # Draw label
            labeled_img = Image.new('RGB', (img.width, img.height + label_img.height), (255, 255, 255))
            labeled_img.paste(img, (0, 0))
            labeled_img.paste(label_img, (0, img.height))  # Paste label under the image
            labeled_images.append(labeled_img)
            label_heights.append(label_img.height)
        
        # Calculate total width and max height (image + label) for the row
        total_width = sum(img.width for img in labeled_images)
        max_height = max(img.height for img in labeled_images)
        
        # Create an empty image for the row (image + label height)
        row_image = Image.new('RGB', (total_width, max_height), (255, 255, 255))
        
        # Paste each labeled image in the row
        x_offset = 0
        for labeled_img in labeled_images:
            row_image.paste(labeled_img, (x_offset, 0))
            x_offset += labeled_img.width
        
        # Add the row to the list of rows
        rows.append(row_image)
    
    # Get the total width and height of the final image
    max_row_width = max(row.size[0] for row in rows)
    total_height = sum(row.size[1] for row in rows) + vertical_space * (len(rows) - 1)
    
    # Create a new blank image with total width and height, including vertical space
    final_image = Image.new('RGB', (max_row_width, total_height), (255, 255, 255))
    
    # Paste each row into the final image with vertical space
    y_offset = 0
    for row in rows:
        final_image.paste(row, (0, y_offset))
        y_offset += row.size[1] + vertical_space
    
    # Save the final combined image
    final_image.save(output_path)
    print(f"Image saved to {output_path}")


def load_images(folder_path, selected_labels, final_reso=256, mid_reso=1.125):
    # load sample images acording to selected labels
    image_paths = sorted(os.listdir(folder_path))
    original_images, original_labels, images, labels = [], [], [], []
    mid_reso = round(mid_reso * final_reso)
    one_transform = [
        transforms.ToTensor(),
        transforms.Resize(mid_reso),
        transforms.CenterCrop((final_reso, final_reso)),
        normalize_01_into_pm1,
    ]
    val_aug = transforms.Compose(one_transform)
    for one_label in selected_labels:
        for image_path in image_paths:
            parts = image_path.split('_')
            label_id = int(parts[0].replace('label', ''))
            if label_id == one_label:
                original_labels.append(label_id)
                image = Image.open(os.path.join(folder_path, image_path))
                image = np.array(image)
                original_images.append(image)
                image = val_aug(image)
                images.append(image)
                labels.append(label_id)
                break
    images = torch.stack(images)
    labels = torch.tensor(labels)
    return original_images, original_labels, images, labels
