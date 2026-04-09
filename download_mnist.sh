#!/bin/bash
# Download MNIST handwritten digit dataset
mkdir -p data
cd data

BASE="https://storage.googleapis.com/cvdf-datasets/mnist"

echo "Downloading MNIST dataset..."
for f in train-images-idx3-ubyte.gz train-labels-idx1-ubyte.gz t10k-images-idx3-ubyte.gz t10k-labels-idx1-ubyte.gz; do
    echo "  → $f"
    curl -sL "$BASE/$f" -o "$f"
    gunzip -f "$f"
done

echo "✓ MNIST downloaded and extracted!"
ls -lh
