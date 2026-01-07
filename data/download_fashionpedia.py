#!/usr/bin/env python3
"""
Download Fashionpedia dataset for fashion retrieval assignment
"""

import os
import requests
from tqdm import tqdm
import zipfile
import json

def download_file(url, filename, chunk_size=8192):
    """Download file with progress bar"""
    print(f"Downloading {filename}...")

    response = requests.get(url, stream=True)
    response.raise_for_status()

    total_size = int(response.headers.get('content-length', 0))

    with open(filename, 'wb') as file, tqdm(
        desc=filename,
        total=total_size,
        unit='B',
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for chunk in response.iter_content(chunk_size=chunk_size):
            file.write(chunk)
            bar.update(len(chunk))

def extract_zip(filename, extract_to='.'):
    """Extract zip file"""
    print(f"Extracting {filename}...")
    with zipfile.ZipFile(filename, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    print(f"Extracted to {extract_to}")

def main():
    """Download Fashionpedia dataset"""

    # Create data directory if it doesn't exist
    os.makedirs('data/fashionpedia', exist_ok=True)
    os.chdir('data/fashionpedia')

    # Fashionpedia download URLs from CVDFoundation
    urls = {
        # Images
        'train_images.zip': 'https://s3.amazonaws.com/ifashionist-dataset/images/train2020.zip',

        # Annotations
        'instances_attributes_train2020.json': 'https://s3.amazonaws.com/ifashionist-dataset/annotations/instances_attributes_train2020.json',
        'attributes_train2020.json': 'https://s3.amazonaws.com/ifashionist-dataset/annotations/attributes_train2020.json',
    }

    print("🎨 Starting Fashionpedia Dataset Download")
    print("This will download ~2GB of data")
    print("=" * 50)

    downloaded_files = []

    for filename, url in urls.items():
        if os.path.exists(filename):
            print(f"✅ {filename} already exists, skipping...")
            continue

        try:
            download_file(url, filename)
            downloaded_files.append(filename)
            print(f"✅ Downloaded {filename}")
        except Exception as e:
            print(f"❌ Failed to download {filename}: {e}")
            continue

    # Extract zip files
    zip_files = [f for f in downloaded_files if f.endswith('.zip')]
    for zip_file in zip_files:
        try:
            extract_zip(zip_file)
            print(f"✅ Extracted {zip_file}")
        except Exception as e:
            print(f"❌ Failed to extract {zip_file}: {e}")

    # Verify download
    print("\n📊 Download Summary:")
    print(f"Downloaded: {len(downloaded_files)} files")

    # Check for expected directories
    expected_dirs = ['train']
    for dir_name in expected_dirs:
        if os.path.exists(dir_name):
            image_count = len([f for f in os.listdir(dir_name) if f.endswith(('.jpg', '.png'))])
            print(f"✅ {dir_name}: {image_count} images")
        else:
            print(f"❌ {dir_name}: directory not found")

    # Check annotation files
    annotation_files = [f for f in downloaded_files if f.endswith('.json')]
    print(f"✅ Annotation files: {len(annotation_files)}")

    print("\n🎉 Fashionpedia dataset download complete!")
    print("Next: Run the dataset selection script")

if __name__ == "__main__":
    main()
