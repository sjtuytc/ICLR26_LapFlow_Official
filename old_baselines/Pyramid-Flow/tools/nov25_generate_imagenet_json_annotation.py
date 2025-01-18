import os
import json
import requests
import pdb


# Base directory for ImageNet dataset
imagenet_root = "data/imagenet-100/"
imagenet_train_dir = "data/imagenet-100/train"  # Update this to your ImageNet directory
output_file = os.path.join(imagenet_root, "imagenet_100_train_annotation.jsonl")
synword_path = os.path.join(imagenet_root, "synset_words.txt")

# Function to load the synset_words.txt file and create a mapping of synset_id to label
def load_synset_mapping(synset_file):
    synset_mapping = {}
    with open(synset_file, "r") as file:
        for line in file:
            # Split by tab
            parts = line.strip().split(" ")
            synset_id = parts[0]  # The synset ID
            label = parts[1].replace(",", "") # The human-readable label
            synset_mapping[synset_id] = label
    return synset_mapping

# Function to convert image name (synset ID) to label
def get_label_for_image(image_path, synset_mapping):
    # Extract synset ID from the image name (assuming the image name is like 'n02108089.jpg')
    synset_id = image_path.split("/")[0]  # If using folder structure like 'n02108089/...'
    label = synset_mapping[synset_id]
    return label


# URL of the synset_words.txt file
url = "https://raw.githubusercontent.com/torch/tutorials/refs/heads/master/7_imagenet_classification/synset_words.txt"

# Send a GET request to download the file
response = requests.get(url)

# Check if the request was successful (status code 200)
if response.status_code == 200:
    # Save the content to a local file
    with open(synword_path, "w") as file:
        file.write(response.text)
    print("synset_words.txt has been downloaded and saved locally.")
else:
    print(f"Failed to download the file. Status code: {response.status_code}")
    raise RuntimeError("Failed to download the file.")

# Example usage:
synset_mapping = load_synset_mapping(synword_path)


# Initialize a list to store the data
data = []

# Traverse through the ImageNet directory
for root, _, files in os.walk(imagenet_train_dir):
    for file in files:
        if file.lower().endswith(('.jpg', '.jpeg', '.png')):  # Check for image files
            image_path = os.path.relpath(os.path.join(root, file), imagenet_train_dir)
            description = get_label_for_image(image_path, synset_mapping)
            data.append({"image": os.path.join(imagenet_train_dir, image_path), "text": description})

# Write to JSONL file
with open(output_file, "w") as f:
    for entry in data:
        json.dump(entry, f)
        f.write("\n")

print(f"JSONL file created: {output_file}")
