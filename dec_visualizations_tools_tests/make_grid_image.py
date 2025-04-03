import os
import numpy as np
from PIL import Image

def create_image_grid(image_folder, output_path, grid_size=(8, 8), image_size=(256, 256)):
    images = []
    
    # Load images
    for i in range(grid_size[0] * grid_size[1]):
        img_path = os.path.join(image_folder, f"{i}.jpg")
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Image {img_path} not found")
        img = Image.open(img_path).resize(image_size)
        images.append(img)
    
    # Create a blank canvas
    grid_width = grid_size[1] * image_size[0]
    grid_height = grid_size[0] * image_size[1]
    grid_image = Image.new('RGB', (grid_width, grid_height))
    
    # Paste images into the grid
    for row in range(grid_size[0]):
        for col in range(grid_size[1]):
            idx = row * grid_size[1] + col
            grid_image.paste(images[idx], (col * image_size[0], row * image_size[1]))
    
    # Save the final grid image
    grid_image.save(output_path)
    print(f"Grid image saved at {output_path}")

# Example usage
create_image_grid(image_folder="./generated_samples/celeba_256/expTuneMar19GVPEMA_ep450_mdopri5", output_path="./generated_samples/celeba_256/expTuneMar19GVPEMA_ep450_mdopri5/grid.jpg")
