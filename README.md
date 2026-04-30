# Neural Network in Pure C 🧠

A from-scratch MNIST digit classifier. No libraries, no frameworks — just C and math.

## Three versions:

### nn.c — The Core Engine
- 784→128→10 MLP with sigmoid + softmax
- Manual backpropagation with cross-entropy loss
- **94.51% accuracy** in 5 epochs (~80 seconds)
- ~280 lines of pure C

### nn_viz.c — The Visualizer  
- 784→64→10 MLP with real-time terminal UI
- Heatmaps of neuron activations, weight feature maps
- Per-digit accuracy bars, loss sparklines, confusion matrix
- **96.88% accuracy** in 10 epochs
- ~500 lines of C

### cnn.c — The CNN
- 28×28 → 8×(5×5 conv + ReLU) → 2×2 max pool → softmax
- Manual backpropagation through convolution, max-pool, and dense layers
- Saves/loads `cnn_mnist.bin`
- **95.00% accuracy** after 3 epochs on a 5k/1k MNIST subset

## Build & Run
```bash
./download_mnist.sh   # Get MNIST (53MB)
clang -O2 -o nn nn.c -lm
./nn

clang -O2 -o nn_viz nn_viz.c -lm
./nn_viz

clang -O2 -o cnn cnn.c -lm
./cnn
```
