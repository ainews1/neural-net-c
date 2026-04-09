/*
 * Neural Network from Scratch in Pure C
 * ======================================
 * No libraries. Just math.
 * 
 * Architecture: 784 inputs → 128 hidden → 10 outputs
 * Trains on MNIST handwritten digits (0-9)
 * Uses: sigmoid activation, cross-entropy loss, SGD
 *
 * Build:  gcc -O2 -o nn nn.c -lm
 * Run:    ./nn
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>

// ============================================================
// Network Architecture
// ============================================================
#define INPUT_SIZE   784   // 28x28 pixel images
#define HIDDEN_SIZE  128   // hidden layer neurons
#define OUTPUT_SIZE  10    // digits 0-9
#define LEARN_RATE   0.1
#define EPOCHS       5
#define BATCH_SIZE   32

// ============================================================
// Network weights and biases (the "brain")
// ============================================================
typedef struct {
    double w1[INPUT_SIZE][HIDDEN_SIZE];   // input → hidden weights
    double b1[HIDDEN_SIZE];               // hidden biases
    double w2[HIDDEN_SIZE][OUTPUT_SIZE];  // hidden → output weights
    double b2[OUTPUT_SIZE];               // output biases

    // Activations (saved for backprop)
    double hidden[HIDDEN_SIZE];
    double output[OUTPUT_SIZE];
} Network;

// ============================================================
// MNIST data structures
// ============================================================
#define TRAIN_SIZE 60000
#define TEST_SIZE  10000

typedef struct {
    double pixels[INPUT_SIZE];  // normalized 0.0 - 1.0
    int label;                  // 0-9
} Sample;

// ============================================================
// Math functions — the building blocks
// ============================================================

// Sigmoid: squashes any number to 0-1 range
// This is how neurons "activate" — large input → close to 1, small → close to 0
double sigmoid(double x) {
    if (x > 500) return 1.0;
    if (x < -500) return 0.0;
    return 1.0 / (1.0 + exp(-x));
}

// Derivative of sigmoid: needed for backpropagation
// Beautiful property: sigmoid'(x) = sigmoid(x) * (1 - sigmoid(x))
double sigmoid_deriv(double s) {
    return s * (1.0 - s);
}

// Softmax: converts raw scores to probabilities (sum to 1.0)
// This is how the network says "I'm 90% sure this is a 7"
void softmax(double *input, double *output, int size) {
    double max_val = input[0];
    for (int i = 1; i < size; i++)
        if (input[i] > max_val) max_val = input[i];

    double sum = 0.0;
    for (int i = 0; i < size; i++) {
        output[i] = exp(input[i] - max_val);  // subtract max for numerical stability
        sum += output[i];
    }
    for (int i = 0; i < size; i++)
        output[i] /= sum;
}

// ============================================================
// Xavier initialization — smart random weights
// ============================================================
// If weights are too big → gradients explode
// If weights are too small → gradients vanish
// Xavier picks the sweet spot based on layer sizes
double xavier_init(int fan_in, int fan_out) {
    double limit = sqrt(6.0 / (fan_in + fan_out));
    return ((double)rand() / RAND_MAX) * 2.0 * limit - limit;
}

void init_network(Network *nn) {
    for (int i = 0; i < INPUT_SIZE; i++)
        for (int j = 0; j < HIDDEN_SIZE; j++)
            nn->w1[i][j] = xavier_init(INPUT_SIZE, HIDDEN_SIZE);

    for (int i = 0; i < HIDDEN_SIZE; i++) {
        nn->b1[i] = 0.0;
        for (int j = 0; j < OUTPUT_SIZE; j++)
            nn->w2[i][j] = xavier_init(HIDDEN_SIZE, OUTPUT_SIZE);
    }

    for (int i = 0; i < OUTPUT_SIZE; i++)
        nn->b2[i] = 0.0;
}

// ============================================================
// Forward Pass — how the network makes predictions
// ============================================================
// Input pixels → multiply by weights → add bias → activate → repeat
// This is literally how your brain processes visual information
void forward(Network *nn, double *input) {
    // Layer 1: Input → Hidden
    for (int j = 0; j < HIDDEN_SIZE; j++) {
        double sum = nn->b1[j];
        for (int i = 0; i < INPUT_SIZE; i++)
            sum += input[i] * nn->w1[i][j];
        nn->hidden[j] = sigmoid(sum);
    }

    // Layer 2: Hidden → Output (raw scores)
    double raw_output[OUTPUT_SIZE];
    for (int j = 0; j < OUTPUT_SIZE; j++) {
        raw_output[j] = nn->b2[j];
        for (int i = 0; i < HIDDEN_SIZE; i++)
            raw_output[j] += nn->hidden[i] * nn->w2[i][j];
    }

    // Softmax to get probabilities
    softmax(raw_output, nn->output, OUTPUT_SIZE);
}

// ============================================================
// Backward Pass (Backpropagation) — how the network LEARNS
// ============================================================
// The magic: compute how much each weight contributed to the error,
// then nudge it in the opposite direction. Repeat millions of times.
// This is calculus (chain rule) applied to make machines intelligent.
void backward(Network *nn, double *input, int label) {
    // Output layer gradients
    // For softmax + cross-entropy, the gradient is beautifully simple:
    // gradient = predicted - actual (one-hot)
    double d_output[OUTPUT_SIZE];
    for (int i = 0; i < OUTPUT_SIZE; i++)
        d_output[i] = nn->output[i] - (i == label ? 1.0 : 0.0);

    // Hidden layer gradients (chain rule!)
    double d_hidden[HIDDEN_SIZE];
    for (int i = 0; i < HIDDEN_SIZE; i++) {
        d_hidden[i] = 0.0;
        for (int j = 0; j < OUTPUT_SIZE; j++)
            d_hidden[i] += d_output[j] * nn->w2[i][j];
        d_hidden[i] *= sigmoid_deriv(nn->hidden[i]);
    }

    // Update weights and biases (gradient descent)
    // w = w - learning_rate * gradient
    double lr = LEARN_RATE / BATCH_SIZE;

    // Update w2 and b2
    for (int i = 0; i < HIDDEN_SIZE; i++)
        for (int j = 0; j < OUTPUT_SIZE; j++)
            nn->w2[i][j] -= lr * nn->hidden[i] * d_output[j];
    for (int j = 0; j < OUTPUT_SIZE; j++)
        nn->b2[j] -= lr * d_output[j];

    // Update w1 and b1
    for (int i = 0; i < INPUT_SIZE; i++)
        for (int j = 0; j < HIDDEN_SIZE; j++)
            nn->w1[i][j] -= lr * input[i] * d_hidden[j];
    for (int j = 0; j < HIDDEN_SIZE; j++)
        nn->b1[j] -= lr * d_hidden[j];
}

// ============================================================
// MNIST file parsing (binary format)
// ============================================================
int swap_endian(int val) {
    return ((val >> 24) & 0xff) | ((val >> 8) & 0xff00) |
           ((val << 8) & 0xff0000) | ((val << 24) & 0xff000000);
}

int load_mnist_images(const char *filename, Sample *samples, int max_samples) {
    FILE *f = fopen(filename, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", filename); return 0; }

    int magic, count, rows, cols;
    fread(&magic, 4, 1, f);
    fread(&count, 4, 1, f);
    fread(&rows, 4, 1, f);
    fread(&cols, 4, 1, f);
    count = swap_endian(count);
    rows = swap_endian(rows);
    cols = swap_endian(cols);

    if (count > max_samples) count = max_samples;

    unsigned char pixel;
    for (int i = 0; i < count; i++)
        for (int j = 0; j < rows * cols; j++) {
            fread(&pixel, 1, 1, f);
            samples[i].pixels[j] = pixel / 255.0;  // normalize to 0-1
        }

    fclose(f);
    return count;
}

int load_mnist_labels(const char *filename, Sample *samples, int max_samples) {
    FILE *f = fopen(filename, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", filename); return 0; }

    int magic, count;
    fread(&magic, 4, 1, f);
    fread(&count, 4, 1, f);
    count = swap_endian(count);

    if (count > max_samples) count = max_samples;

    unsigned char label;
    for (int i = 0; i < count; i++) {
        fread(&label, 1, 1, f);
        samples[i].label = label;
    }

    fclose(f);
    return count;
}

// ============================================================
// Visualization — see what the network sees
// ============================================================
void print_digit(double *pixels) {
    const char *shades = " .:-=+*#%@";
    for (int y = 0; y < 28; y++) {
        for (int x = 0; x < 28; x++) {
            int idx = (int)(pixels[y * 28 + x] * 9.99);
            if (idx > 9) idx = 9;
            printf("%c", shades[idx]);
        }
        printf("\n");
    }
}

void print_prediction(Network *nn, int label) {
    printf("Prediction: ");
    int pred = 0;
    double max_p = nn->output[0];
    for (int i = 1; i < OUTPUT_SIZE; i++)
        if (nn->output[i] > max_p) { max_p = nn->output[i]; pred = i; }

    for (int i = 0; i < OUTPUT_SIZE; i++) {
        int bar_len = (int)(nn->output[i] * 30);
        printf("  %d: [", i);
        for (int b = 0; b < bar_len; b++) printf("█");
        for (int b = bar_len; b < 30; b++) printf(" ");
        printf("] %5.1f%%%s\n", nn->output[i] * 100,
               i == pred ? " ◄ PREDICTED" : (i == label ? " ◄ ACTUAL" : ""));
    }
    printf("\n  Result: %s (predicted %d, actual %d)\n",
           pred == label ? "✅ CORRECT" : "❌ WRONG", pred, label);
}

// ============================================================
// Training loop — where learning happens
// ============================================================
void print_progress(int current, int total, double loss, double acc) {
    int bar_width = 40;
    float progress = (float)current / total;
    int filled = (int)(bar_width * progress);

    printf("\r  [");
    for (int i = 0; i < bar_width; i++)
        printf(i < filled ? "█" : "░");
    printf("] %5.1f%% | loss: %.4f | acc: %.1f%%", progress * 100, loss, acc * 100);
    fflush(stdout);
}

// ============================================================
// Main — let's train a brain!
// ============================================================
int main() {
    printf("\n");
    printf("  ╔══════════════════════════════════════════╗\n");
    printf("  ║  Neural Network from Scratch in Pure C   ║\n");
    printf("  ║  784 → 128 → 10  (MNIST digit classifier)║\n");
    printf("  ╚══════════════════════════════════════════╝\n\n");

    srand(time(NULL));

    // Allocate data
    printf("  Loading MNIST data...\n");
    Sample *train_data = malloc(TRAIN_SIZE * sizeof(Sample));
    Sample *test_data  = malloc(TEST_SIZE * sizeof(Sample));
    if (!train_data || !test_data) {
        fprintf(stderr, "Out of memory!\n");
        return 1;
    }

    // Load MNIST
    int n_train = load_mnist_images("data/train-images-idx3-ubyte", train_data, TRAIN_SIZE);
    load_mnist_labels("data/train-labels-idx1-ubyte", train_data, TRAIN_SIZE);
    int n_test = load_mnist_images("data/t10k-images-idx3-ubyte", test_data, TEST_SIZE);
    load_mnist_labels("data/t10k-labels-idx1-ubyte", test_data, TEST_SIZE);

    if (n_train == 0 || n_test == 0) {
        printf("\n  ⚠  MNIST data not found! Downloading...\n");
        printf("  Run: ./download_mnist.sh\n\n");
        free(train_data); free(test_data);
        return 1;
    }

    printf("  ✓ Loaded %d training + %d test samples\n\n", n_train, n_test);

    // Initialize network
    Network *nn = malloc(sizeof(Network));
    if (!nn) { fprintf(stderr, "Out of memory!\n"); return 1; }
    init_network(nn);

    printf("  Network initialized: %d parameters\n",
           INPUT_SIZE * HIDDEN_SIZE + HIDDEN_SIZE +
           HIDDEN_SIZE * OUTPUT_SIZE + OUTPUT_SIZE);
    printf("  Xavier weight initialization ✓\n\n");

    // Training
    for (int epoch = 0; epoch < EPOCHS; epoch++) {
        printf("  ━━━ Epoch %d/%d ━━━\n", epoch + 1, EPOCHS);

        // Shuffle training data (Fisher-Yates)
        for (int i = n_train - 1; i > 0; i--) {
            int j = rand() % (i + 1);
            Sample tmp = train_data[i];
            train_data[i] = train_data[j];
            train_data[j] = tmp;
        }

        double total_loss = 0;
        int correct = 0;

        for (int i = 0; i < n_train; i++) {
            // Forward pass
            forward(nn, train_data[i].pixels);

            // Cross-entropy loss
            double p = nn->output[train_data[i].label];
            if (p < 1e-10) p = 1e-10;
            total_loss += -log(p);

            // Check accuracy
            int pred = 0;
            for (int k = 1; k < OUTPUT_SIZE; k++)
                if (nn->output[k] > nn->output[pred]) pred = k;
            if (pred == train_data[i].label) correct++;

            // Backward pass
            backward(nn, train_data[i].pixels, train_data[i].label);

            // Progress bar every 1000 samples
            if ((i + 1) % 1000 == 0)
                print_progress(i + 1, n_train,
                              total_loss / (i + 1),
                              (double)correct / (i + 1));
        }

        printf("\n  Train: loss=%.4f acc=%.2f%%\n",
               total_loss / n_train, 100.0 * correct / n_train);

        // Test accuracy
        int test_correct = 0;
        for (int i = 0; i < n_test; i++) {
            forward(nn, test_data[i].pixels);
            int pred = 0;
            for (int k = 1; k < OUTPUT_SIZE; k++)
                if (nn->output[k] > nn->output[pred]) pred = k;
            if (pred == test_data[i].label) test_correct++;
        }
        printf("  Test:  acc=%.2f%% (%d/%d)\n\n",
               100.0 * test_correct / n_test, test_correct, n_test);
    }

    // Show some predictions
    printf("  ━━━ Sample Predictions ━━━\n\n");
    for (int i = 0; i < 5; i++) {
        int idx = rand() % n_test;
        printf("  ── Test sample #%d ──\n", idx);
        print_digit(test_data[idx].pixels);
        forward(nn, test_data[idx].pixels);
        print_prediction(nn, test_data[idx].label);
        printf("\n");
    }

    // Final stats
    int final_correct = 0;
    for (int i = 0; i < n_test; i++) {
        forward(nn, test_data[i].pixels);
        int pred = 0;
        for (int k = 1; k < OUTPUT_SIZE; k++)
            if (nn->output[k] > nn->output[pred]) pred = k;
        if (pred == test_data[i].label) final_correct++;
    }
    printf("  ╔══════════════════════════════════════════╗\n");
    printf("  ║  Final Accuracy: %5.2f%% (%d/%d)       ║\n",
           100.0 * final_correct / n_test, final_correct, n_test);
    printf("  ╚══════════════════════════════════════════╝\n\n");

    free(nn);
    free(train_data);
    free(test_data);
    return 0;
}
