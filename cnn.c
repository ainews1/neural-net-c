/*
 * CNN for MNIST in pure C
 * =======================
 * Architecture: 28x28 -> 8x(5x5 conv + ReLU) -> 2x2 max pool -> softmax
 * This is intentionally small and readable: no libraries, no tensors.
 *
 * Build: clang -O2 -o cnn cnn.c -lm
 * Run:   ./cnn
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define IMG 28
#define K 5
#define FILTERS 8
#define CONV 24
#define POOL 12
#define FLAT (FILTERS * POOL * POOL)
#define OUT 10
#define TRAIN_LIMIT 5000
#define TEST_LIMIT 1000
#define EPOCHS 3
#define LR 0.01
#define CHECKPOINT "cnn_mnist.bin"

typedef struct { double pixels[IMG * IMG]; int label; } Sample;

typedef struct {
    double conv_w[FILTERS][K][K];
    double conv_b[FILTERS];
    double fc_w[FLAT][OUT];
    double fc_b[OUT];

    double conv[FILTERS][CONV][CONV];
    double relu[FILTERS][CONV][CONV];
    double pool[FILTERS][POOL][POOL];
    int max_y[FILTERS][POOL][POOL];
    int max_x[FILTERS][POOL][POOL];
    double probs[OUT];
} CNN;

static int swap_endian(int v) {
    return ((v >> 24) & 0xff) | ((v >> 8) & 0xff00) | ((v << 8) & 0xff0000) | ((v << 24) & 0xff000000);
}

static int load_images(const char *filename, Sample *samples, int max_samples) {
    FILE *f = fopen(filename, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", filename); return 0; }
    int magic, count, rows, cols;
    fread(&magic, 4, 1, f); fread(&count, 4, 1, f); fread(&rows, 4, 1, f); fread(&cols, 4, 1, f);
    count = swap_endian(count); rows = swap_endian(rows); cols = swap_endian(cols);
    if (count > max_samples) count = max_samples;
    for (int i = 0; i < count; i++) {
        for (int j = 0; j < rows * cols; j++) {
            unsigned char px; fread(&px, 1, 1, f);
            samples[i].pixels[j] = px / 255.0;
        }
    }
    fclose(f);
    return count;
}

static int load_labels(const char *filename, Sample *samples, int max_samples) {
    FILE *f = fopen(filename, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", filename); return 0; }
    int magic, count;
    fread(&magic, 4, 1, f); fread(&count, 4, 1, f);
    count = swap_endian(count);
    if (count > max_samples) count = max_samples;
    for (int i = 0; i < count; i++) { unsigned char label; fread(&label, 1, 1, f); samples[i].label = label; }
    fclose(f);
    return count;
}

static double rand_uniform(double lo, double hi) {
    return lo + (double)rand() / RAND_MAX * (hi - lo);
}

static void init_cnn(CNN *cnn) {
    double conv_scale = sqrt(2.0 / (K * K));
    for (int f = 0; f < FILTERS; f++) {
        cnn->conv_b[f] = 0.0;
        for (int y = 0; y < K; y++)
            for (int x = 0; x < K; x++)
                cnn->conv_w[f][y][x] = rand_uniform(-conv_scale, conv_scale);
    }
    double fc_scale = sqrt(6.0 / (FLAT + OUT));
    for (int i = 0; i < FLAT; i++)
        for (int j = 0; j < OUT; j++)
            cnn->fc_w[i][j] = rand_uniform(-fc_scale, fc_scale);
    for (int j = 0; j < OUT; j++) cnn->fc_b[j] = 0.0;
}

static void softmax(double *scores, double *probs) {
    double m = scores[0];
    for (int i = 1; i < OUT; i++) if (scores[i] > m) m = scores[i];
    double sum = 0.0;
    for (int i = 0; i < OUT; i++) { probs[i] = exp(scores[i] - m); sum += probs[i]; }
    for (int i = 0; i < OUT; i++) probs[i] /= sum;
}

static void forward(CNN *cnn, const double *img) {
    for (int f = 0; f < FILTERS; f++) {
        for (int y = 0; y < CONV; y++) {
            for (int x = 0; x < CONV; x++) {
                double s = cnn->conv_b[f];
                for (int ky = 0; ky < K; ky++)
                    for (int kx = 0; kx < K; kx++)
                        s += img[(y + ky) * IMG + (x + kx)] * cnn->conv_w[f][ky][kx];
                cnn->conv[f][y][x] = s;
                cnn->relu[f][y][x] = s > 0.0 ? s : 0.0;
            }
        }
    }

    for (int f = 0; f < FILTERS; f++)
        for (int py = 0; py < POOL; py++)
            for (int px = 0; px < POOL; px++) {
                int by = py * 2, bx = px * 2;
                double best = cnn->relu[f][by][bx];
                int iy = by, ix = bx;
                for (int dy = 0; dy < 2; dy++)
                    for (int dx = 0; dx < 2; dx++) {
                        double v = cnn->relu[f][by + dy][bx + dx];
                        if (v > best) { best = v; iy = by + dy; ix = bx + dx; }
                    }
                cnn->pool[f][py][px] = best;
                cnn->max_y[f][py][px] = iy;
                cnn->max_x[f][py][px] = ix;
            }

    double scores[OUT];
    for (int j = 0; j < OUT; j++) scores[j] = cnn->fc_b[j];
    int idx = 0;
    for (int f = 0; f < FILTERS; f++)
        for (int y = 0; y < POOL; y++)
            for (int x = 0; x < POOL; x++, idx++)
                for (int j = 0; j < OUT; j++)
                    scores[j] += cnn->pool[f][y][x] * cnn->fc_w[idx][j];
    softmax(scores, cnn->probs);
}

static int predict(CNN *cnn) {
    int pred = 0;
    for (int i = 1; i < OUT; i++) if (cnn->probs[i] > cnn->probs[pred]) pred = i;
    return pred;
}

static void backward(CNN *cnn, const double *img, int label) {
    double d_scores[OUT];
    for (int j = 0; j < OUT; j++) d_scores[j] = cnn->probs[j] - (j == label ? 1.0 : 0.0);

    double d_pool[FILTERS][POOL][POOL] = {{{0}}};
    int idx = 0;
    for (int f = 0; f < FILTERS; f++)
        for (int y = 0; y < POOL; y++)
            for (int x = 0; x < POOL; x++, idx++) {
                for (int j = 0; j < OUT; j++) {
                    d_pool[f][y][x] += d_scores[j] * cnn->fc_w[idx][j];
                    cnn->fc_w[idx][j] -= LR * cnn->pool[f][y][x] * d_scores[j];
                }
            }
    for (int j = 0; j < OUT; j++) cnn->fc_b[j] -= LR * d_scores[j];

    double d_relu[FILTERS][CONV][CONV] = {{{0}}};
    for (int f = 0; f < FILTERS; f++)
        for (int y = 0; y < POOL; y++)
            for (int x = 0; x < POOL; x++)
                d_relu[f][cnn->max_y[f][y][x]][cnn->max_x[f][y][x]] += d_pool[f][y][x];

    for (int f = 0; f < FILTERS; f++) {
        double grad_b = 0.0;
        double grad_w[K][K] = {{0}};
        for (int y = 0; y < CONV; y++)
            for (int x = 0; x < CONV; x++) {
                double g = cnn->conv[f][y][x] > 0.0 ? d_relu[f][y][x] : 0.0;
                grad_b += g;
                for (int ky = 0; ky < K; ky++)
                    for (int kx = 0; kx < K; kx++)
                        grad_w[ky][kx] += img[(y + ky) * IMG + (x + kx)] * g;
            }
        cnn->conv_b[f] -= LR * grad_b;
        for (int ky = 0; ky < K; ky++)
            for (int kx = 0; kx < K; kx++)
                cnn->conv_w[f][ky][kx] -= LR * grad_w[ky][kx];
    }
}

static int save_cnn(CNN *cnn, const char *path) {
    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    fwrite("CNN1", 1, 4, f);
    fwrite(cnn->conv_w, sizeof(cnn->conv_w), 1, f);
    fwrite(cnn->conv_b, sizeof(cnn->conv_b), 1, f);
    fwrite(cnn->fc_w, sizeof(cnn->fc_w), 1, f);
    fwrite(cnn->fc_b, sizeof(cnn->fc_b), 1, f);
    fclose(f);
    return 1;
}

static int load_cnn(CNN *cnn, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    char magic[4];
    fread(magic, 1, 4, f);
    if (memcmp(magic, "CNN1", 4) != 0) { fclose(f); return 0; }
    fread(cnn->conv_w, sizeof(cnn->conv_w), 1, f);
    fread(cnn->conv_b, sizeof(cnn->conv_b), 1, f);
    fread(cnn->fc_w, sizeof(cnn->fc_w), 1, f);
    fread(cnn->fc_b, sizeof(cnn->fc_b), 1, f);
    fclose(f);
    return 1;
}

int main(void) {
    srand(42);
    printf("\n  CNN from Scratch in Pure C\n  28x28 -> 8 conv filters -> maxpool -> softmax\n\n");

    Sample *train = malloc(TRAIN_LIMIT * sizeof(Sample));
    Sample *test = malloc(TEST_LIMIT * sizeof(Sample));
    CNN *cnn = malloc(sizeof(CNN));
    if (!train || !test || !cnn) { fprintf(stderr, "Out of memory\n"); return 1; }

    int n_train = load_images("data/train-images-idx3-ubyte", train, TRAIN_LIMIT);
    load_labels("data/train-labels-idx1-ubyte", train, TRAIN_LIMIT);
    int n_test = load_images("data/t10k-images-idx3-ubyte", test, TEST_LIMIT);
    load_labels("data/t10k-labels-idx1-ubyte", test, TEST_LIMIT);
    if (!n_train || !n_test) { fprintf(stderr, "Run ./download_mnist.sh first.\n"); return 1; }

    init_cnn(cnn);
    if (load_cnn(cnn, CHECKPOINT)) printf("  Loaded checkpoint %s\n", CHECKPOINT);

    for (int epoch = 0; epoch < EPOCHS; epoch++) {
        for (int i = n_train - 1; i > 0; i--) { int j = rand() % (i + 1); Sample t = train[i]; train[i] = train[j]; train[j] = t; }
        double loss = 0.0; int correct = 0;
        for (int i = 0; i < n_train; i++) {
            forward(cnn, train[i].pixels);
            double p = cnn->probs[train[i].label]; if (p < 1e-12) p = 1e-12;
            loss += -log(p);
            if (predict(cnn) == train[i].label) correct++;
            backward(cnn, train[i].pixels, train[i].label);
            if ((i + 1) % 500 == 0) {
                printf("\r  epoch %d/%d %5.1f%% loss %.4f acc %.1f%%", epoch + 1, EPOCHS, 100.0 * (i + 1) / n_train, loss / (i + 1), 100.0 * correct / (i + 1));
                fflush(stdout);
            }
        }
        int test_correct = 0;
        for (int i = 0; i < n_test; i++) { forward(cnn, test[i].pixels); if (predict(cnn) == test[i].label) test_correct++; }
        printf("\n  test acc %.2f%% (%d/%d)\n", 100.0 * test_correct / n_test, test_correct, n_test);
    }

    if (save_cnn(cnn, CHECKPOINT)) printf("  Saved checkpoint %s\n", CHECKPOINT);

    free(cnn); free(train); free(test);
    return 0;
}
