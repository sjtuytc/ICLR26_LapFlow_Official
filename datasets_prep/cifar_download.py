import os
import requests
import tarfile

def download_and_unzip_cifar10(url, output_dir):
    # File name to save the downloaded dataset
    file_name = url.split('/')[-1]
    file_path = os.path.join(output_dir, file_name)
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Download the dataset
    print("Downloading CIFAR-10 dataset...")
    response = requests.get(url, stream=True)
    with open(file_path, 'wb') as f:
        for chunk in response.iter_content(chunk_size=1024):
            if chunk:
                f.write(chunk)
    print("Download complete.")
    
    # Extract the tar file
    if file_path.endswith('.tar.gz'):
        print("Extracting dataset...")
        with tarfile.open(file_path, 'r:gz') as tar:
            tar.extractall(path=output_dir)
        print("Extraction complete.")

# URL for CIFAR-10 dataset
cifar10_url = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
output_directory = "./data/cifar10"

download_and_unzip_cifar10(cifar10_url, output_directory)