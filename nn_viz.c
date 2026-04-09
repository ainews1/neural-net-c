/*
 * Neural Network Visualizer — Watch a Brain Learn in Real-Time
 * =============================================================
 * Terminal UI showing:
 *   - Live neuron activations (hidden layer heatmap)
 *   - Weight matrix visualization (input→hidden connections)
 *   - Training metrics (loss, accuracy, epoch)
 *   - Current digit being processed (ASCII art)
 *   - Output probabilities bar chart
 *   - Confusion matrix (what digits confuse the network)
 *
 * Build: clang -O2 -o nn_viz nn_viz.c -lm
 * Run:   ./nn_viz
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <signal.h>

// ── Architecture ──
#define INPUT_SIZE   784
#define HIDDEN_SIZE  64     // smaller for better visualization
#define OUTPUT_SIZE  10
#define LEARN_RATE   0.15
#define EPOCHS       10
#define TRAIN_SIZE   60000
#define TEST_SIZE    10000

// ── ANSI Terminal Codes ──
#define ESC          "\033"
#define CLEAR        ESC "[2J"
#define HOME         ESC "[H"
#define HIDE_CURSOR  ESC "[?25l"
#define SHOW_CURSOR  ESC "[?25h"
#define BOLD         ESC "[1m"
#define DIM          ESC "[2m"
#define RESET        ESC "[0m"
#define SAVE_POS     ESC "[s"
#define REST_POS     ESC "[u"

// Move cursor to row, col (1-indexed)
#define GOTO(r, c)   printf(ESC "[%d;%dH", (r), (c))

// 256-color foreground/background
#define FG256(n)     printf(ESC "[38;5;%dm", (n))
#define BG256(n)     printf(ESC "[48;5;%dm", (n))
#define FGRESET      printf(ESC "[39m")
#define BGRESET      printf(ESC "[49m")

// True color (24-bit)
#define FG_RGB(r,g,b)  printf(ESC "[38;2;%d;%d;%dm", (r), (g), (b))
#define BG_RGB(r,g,b)  printf(ESC "[48;2;%d;%d;%dm", (r), (g), (b))

// ── Network ──
typedef struct {
    double w1[INPUT_SIZE][HIDDEN_SIZE];
    double b1[HIDDEN_SIZE];
    double w2[HIDDEN_SIZE][OUTPUT_SIZE];
    double b2[OUTPUT_SIZE];
    double hidden[HIDDEN_SIZE];
    double output[OUTPUT_SIZE];
} Network;

// ── Data ──
typedef struct {
    double pixels[INPUT_SIZE];
    int label;
} Sample;

// ── Training stats ──
typedef struct {
    int epoch;
    int sample_idx;
    int total_samples;
    int correct;
    int total;
    double loss;
    double running_loss;
    int predictions[OUTPUT_SIZE];  // count per digit
    int confusion[OUTPUT_SIZE][OUTPUT_SIZE]; // [actual][predicted]
    double test_acc;
    int last_pred;
    int last_label;
    int last_correct;
    double epoch_accs[EPOCHS];
    double epoch_losses[EPOCHS];
    int epochs_done;
} Stats;

// ── Globals ──
static volatile int running = 1;
static int term_rows = 50, term_cols = 120;

void handle_sigint(int sig) {
    (void)sig;
    running = 0;
}

void get_terminal_size(void) {
    struct winsize w;
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &w) == 0) {
        term_rows = w.ws_row;
        term_cols = w.ws_col;
    }
}

// ── Math ──
double sigmoid(double x) {
    if (x > 500) return 1.0;
    if (x < -500) return 0.0;
    return 1.0 / (1.0 + exp(-x));
}

double sigmoid_deriv(double s) { return s * (1.0 - s); }

void softmax(double *in, double *out, int n) {
    double mx = in[0];
    for (int i = 1; i < n; i++) if (in[i] > mx) mx = in[i];
    double s = 0;
    for (int i = 0; i < n; i++) { out[i] = exp(in[i] - mx); s += out[i]; }
    for (int i = 0; i < n; i++) out[i] /= s;
}

double xavier(int fi, int fo) {
    double lim = sqrt(6.0 / (fi + fo));
    return ((double)rand() / RAND_MAX) * 2.0 * lim - lim;
}

void init_network(Network *nn) {
    for (int i = 0; i < INPUT_SIZE; i++)
        for (int j = 0; j < HIDDEN_SIZE; j++)
            nn->w1[i][j] = xavier(INPUT_SIZE, HIDDEN_SIZE);
    for (int i = 0; i < HIDDEN_SIZE; i++) {
        nn->b1[i] = 0;
        for (int j = 0; j < OUTPUT_SIZE; j++)
            nn->w2[i][j] = xavier(HIDDEN_SIZE, OUTPUT_SIZE);
    }
    for (int i = 0; i < OUTPUT_SIZE; i++) nn->b2[i] = 0;
}

void forward(Network *nn, double *input) {
    for (int j = 0; j < HIDDEN_SIZE; j++) {
        double sum = nn->b1[j];
        for (int i = 0; i < INPUT_SIZE; i++) sum += input[i] * nn->w1[i][j];
        nn->hidden[j] = sigmoid(sum);
    }
    double raw[OUTPUT_SIZE];
    for (int j = 0; j < OUTPUT_SIZE; j++) {
        raw[j] = nn->b2[j];
        for (int i = 0; i < HIDDEN_SIZE; i++) raw[j] += nn->hidden[i] * nn->w2[i][j];
    }
    softmax(raw, nn->output, OUTPUT_SIZE);
}

void backward(Network *nn, double *input, int label) {
    double d_out[OUTPUT_SIZE];
    for (int i = 0; i < OUTPUT_SIZE; i++)
        d_out[i] = nn->output[i] - (i == label ? 1.0 : 0.0);
    double d_hid[HIDDEN_SIZE];
    for (int i = 0; i < HIDDEN_SIZE; i++) {
        d_hid[i] = 0;
        for (int j = 0; j < OUTPUT_SIZE; j++) d_hid[i] += d_out[j] * nn->w2[i][j];
        d_hid[i] *= sigmoid_deriv(nn->hidden[i]);
    }
    double lr = LEARN_RATE;
    for (int i = 0; i < HIDDEN_SIZE; i++)
        for (int j = 0; j < OUTPUT_SIZE; j++)
            nn->w2[i][j] -= lr * nn->hidden[i] * d_out[j];
    for (int j = 0; j < OUTPUT_SIZE; j++) nn->b2[j] -= lr * d_out[j];
    for (int i = 0; i < INPUT_SIZE; i++)
        for (int j = 0; j < HIDDEN_SIZE; j++)
            nn->w1[i][j] -= lr * input[i] * d_hid[j];
    for (int j = 0; j < HIDDEN_SIZE; j++) nn->b1[j] -= lr * d_hid[j];
}

// ── MNIST Loading ──
int swap32(int v) {
    return ((v>>24)&0xff)|((v>>8)&0xff00)|((v<<8)&0xff0000)|((v<<24)&0xff000000);
}

int load_images(const char *f, Sample *s, int max) {
    FILE *fp = fopen(f, "rb"); if (!fp) return 0;
    int h[4]; fread(h, 4, 4, fp);
    int n = swap32(h[1]); if (n > max) n = max;
    unsigned char px;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < 784; j++) { fread(&px, 1, 1, fp); s[i].pixels[j] = px / 255.0; }
    fclose(fp); return n;
}

void load_labels(const char *f, Sample *s, int max) {
    FILE *fp = fopen(f, "rb"); if (!fp) return;
    int h[2]; fread(h, 4, 2, fp);
    int n = swap32(h[1]); if (n > max) n = max;
    unsigned char l;
    for (int i = 0; i < n; i++) { fread(&l, 1, 1, fp); s[i].label = l; }
    fclose(fp);
}

// ── Color helpers ──

// Heat color: 0.0=cool blue → 0.5=green → 1.0=hot red
void heat_color(double val, int *r, int *g, int *b) {
    val = val < 0 ? 0 : (val > 1 ? 1 : val);
    if (val < 0.25)      { *r = 0;   *g = (int)(val*4*255);   *b = 255; }
    else if (val < 0.5)  { *r = 0;   *g = 255; *b = (int)((0.5-val)*4*255); }
    else if (val < 0.75) { *r = (int)((val-0.5)*4*255); *g = 255; *b = 0; }
    else                 { *r = 255; *g = (int)((1.0-val)*4*255); *b = 0; }
}

// Weight color: negative=blue, zero=black, positive=red
void weight_color(double val, int *r, int *g, int *b) {
    double clamped = val < -1 ? -1 : (val > 1 ? 1 : val);
    if (clamped < 0) {
        *r = 0; *g = 0; *b = (int)(-clamped * 255);
    } else {
        *r = (int)(clamped * 255); *g = 0; *b = 0;
    }
}

// ── Drawing functions ──

void draw_box(int row, int col, int h, int w, const char *title) {
    GOTO(row, col);
    printf("╭");
    if (title) {
        printf("─ " BOLD "%s" RESET " ", title);
        for (int i = 0; i < w - 5 - (int)strlen(title); i++) printf("─");
    } else {
        for (int i = 0; i < w - 2; i++) printf("─");
    }
    printf("╮");

    for (int r = 1; r < h - 1; r++) {
        GOTO(row + r, col);
        printf("│");
        GOTO(row + r, col + w - 1);
        printf("│");
    }

    GOTO(row + h - 1, col);
    printf("╰");
    for (int i = 0; i < w - 2; i++) printf("─");
    printf("╯");
}

// Draw current digit being processed
void draw_digit(int row, int col, double *pixels) {
    const char *shades[] = {" ", "░", "▒", "▓", "█"};
    for (int y = 0; y < 14; y++) {       // 28→14 by averaging 2 rows
        GOTO(row + y, col);
        for (int x = 0; x < 14; x++) {   // 28→14 by averaging 2 cols
            double avg = (pixels[(y*2)*28 + x*2] + pixels[(y*2)*28 + x*2+1] +
                         pixels[(y*2+1)*28 + x*2] + pixels[(y*2+1)*28 + x*2+1]) / 4.0;
            int r, g, b;
            // Cyan/white color for digit pixels
            int brightness = (int)(avg * 255);
            FG_RGB(brightness/2, brightness, brightness);
            printf("%s", shades[(int)(avg * 4.99)]);
        }
        printf(RESET);
    }
}

// Draw hidden layer neuron activations as a heatmap grid
void draw_hidden_activations(int row, int col, Network *nn) {
    // 64 neurons → 8x8 grid
    int grid_w = 8, grid_h = 8;
    for (int y = 0; y < grid_h; y++) {
        GOTO(row + y, col);
        for (int x = 0; x < grid_w; x++) {
            int idx = y * grid_w + x;
            double val = nn->hidden[idx];
            int r, g, b;
            heat_color(val, &r, &g, &b);
            BG_RGB(r, g, b);
            // Show activation value
            if (val > 0.9) printf(BOLD "█" RESET);
            else if (val > 0.5) { BG_RGB(r, g, b); printf("▓" RESET); }
            else if (val > 0.2) { BG_RGB(r, g, b); printf("▒" RESET); }
            else { BG_RGB(r, g, b); printf("░" RESET); }
            printf(RESET);
        }
    }
}

// Draw weight matrix visualization (what each hidden neuron "looks for")
// Shows the top 4 most-active hidden neurons' weight patterns
void draw_weight_features(int row, int col, Network *nn) {
    // Find the 4 most active neurons
    int top[4] = {0, 1, 2, 3};
    for (int i = 0; i < HIDDEN_SIZE; i++) {
        for (int t = 0; t < 4; t++) {
            if (nn->hidden[i] > nn->hidden[top[t]]) {
                for (int s = 3; s > t; s--) top[s] = top[s-1];
                top[t] = i;
                break;
            }
        }
    }

    for (int n = 0; n < 4; n++) {
        int neuron = top[n];
        int ox = col + n * 9;

        GOTO(row - 1, ox);
        FG_RGB(100, 200, 255);
        printf("N%-2d %.0f%%", neuron, nn->hidden[neuron] * 100);
        printf(RESET);

        // Find weight range for this neuron
        double wmin = nn->w1[0][neuron], wmax = nn->w1[0][neuron];
        for (int i = 1; i < INPUT_SIZE; i++) {
            if (nn->w1[i][neuron] < wmin) wmin = nn->w1[i][neuron];
            if (nn->w1[i][neuron] > wmax) wmax = nn->w1[i][neuron];
        }
        double wrange = wmax - wmin;
        if (wrange < 1e-10) wrange = 1;

        // Draw 7x7 downsampled weight pattern (28→7 by averaging 4x4 blocks)
        for (int y = 0; y < 7; y++) {
            GOTO(row + y, ox);
            for (int x = 0; x < 7; x++) {
                double sum = 0;
                for (int dy = 0; dy < 4; dy++)
                    for (int dx = 0; dx < 4; dx++)
                        sum += nn->w1[(y*4+dy)*28 + x*4+dx][neuron];
                sum /= 16.0;
                double norm = (sum - wmin) / wrange;
                int r, g, b;
                weight_color(sum * 3.0, &r, &g, &b);  // amplify for visibility
                BG_RGB(r, g, b);
                printf(" ");
                printf(RESET);
            }
            printf(" ");
        }
    }
}

// Draw output probability bars
void draw_output_bars(int row, int col, Network *nn, int label) {
    int bar_max = 25;
    int pred = 0;
    for (int i = 1; i < OUTPUT_SIZE; i++)
        if (nn->output[i] > nn->output[pred]) pred = i;

    for (int i = 0; i < OUTPUT_SIZE; i++) {
        GOTO(row + i, col);
        int bar_len = (int)(nn->output[i] * bar_max);
        double conf = nn->output[i] * 100;

        // Digit label
        if (i == pred && i == label) FG_RGB(0, 255, 100);       // correct = green
        else if (i == pred)          FG_RGB(255, 80, 80);        // wrong = red
        else if (i == label)         FG_RGB(255, 200, 0);        // actual = yellow
        else                         FG_RGB(120, 120, 140);      // other = gray

        printf(BOLD "%d" RESET " ", i);

        // Bar
        for (int b = 0; b < bar_len; b++) {
            int r, g, b2;
            heat_color((double)b / bar_max, &r, &g, &b2);
            BG_RGB(r, g, b2);
            printf(" ");
        }
        printf(RESET);

        // Clear remaining bar area
        for (int b = bar_len; b < bar_max; b++) printf(" ");

        // Percentage
        if (conf > 1.0)
            printf(" %5.1f%%", conf);
        else
            printf("      ");

        // Markers
        if (i == pred && i == label)  printf(" ✅");
        else if (i == pred)           printf(" ✗");
        else if (i == label)          printf(" ◄");
        else                          printf("  ");
    }
}

// Draw training loss/accuracy sparkline
void draw_sparkline(int row, int col, double *values, int count, int height, const char *label) {
    if (count < 1) return;

    double mn = values[0], mx = values[0];
    for (int i = 1; i < count; i++) {
        if (values[i] < mn) mn = values[i];
        if (values[i] > mx) mx = values[i];
    }
    double range = mx - mn;
    if (range < 0.001) range = 0.001;

    GOTO(row, col);
    printf(DIM "%s" RESET, label);

    // Draw sparkline using braille-like chars
    const char *blocks[] = {"▁", "▂", "▃", "▄", "▅", "▆", "▇", "█"};
    GOTO(row + 1, col);
    for (int i = 0; i < count && i < 30; i++) {
        double norm = (values[i] - mn) / range;
        int idx = (int)(norm * 7.99);
        if (idx > 7) idx = 7;
        FG_RGB(100, 180, 255);
        printf("%s", blocks[idx]);
    }
    printf(RESET);

    GOTO(row + 2, col);
    printf(DIM "%.2f → %.2f" RESET, count > 0 ? values[0] : 0, count > 0 ? values[count-1] : 0);
}

// Draw mini confusion matrix
void draw_confusion(int row, int col, Stats *st) {
    // Just show the diagonal (correct) vs total for each digit
    GOTO(row, col);
    printf(DIM "Digit accuracy:" RESET);
    for (int i = 0; i < 10; i++) {
        GOTO(row + 1 + i, col);
        int total = 0, correct = st->confusion[i][i];
        for (int j = 0; j < 10; j++) total += st->confusion[i][j];
        double acc = total > 0 ? (double)correct / total * 100 : 0;

        FG_RGB(120, 120, 140);
        printf("%d ", i);

        // Mini bar
        int bar = (int)(acc / 5);  // 0-20 chars
        if (acc > 95) FG_RGB(0, 255, 100);
        else if (acc > 85) FG_RGB(255, 200, 0);
        else FG_RGB(255, 80, 80);

        for (int b = 0; b < bar; b++) printf("█");
        for (int b = bar; b < 20; b++) printf(DIM "░" RESET);
        printf(" %4.1f%%", acc);
        printf(RESET);
    }
}

// ── Main visualization loop ──
void draw_frame(Network *nn, double *pixels, Stats *st) {
    printf(HOME);

    // ── Header ──
    GOTO(1, 2);
    FG_RGB(100, 200, 255);
    printf(BOLD "🧠 Neural Network Visualizer" RESET);
    FG_RGB(80, 80, 100);
    printf("  │  784 → %d → 10  │  ", HIDDEN_SIZE);
    printf("Epoch %d/%d  Sample %d/%d",
           st->epoch, EPOCHS, st->sample_idx, st->total_samples);
    printf(RESET);

    // ── Row 1: Input digit + Hidden activations + Weight features ──

    // Input digit
    draw_box(3, 2, 16, 16, "Input");
    draw_digit(4, 3, pixels);

    // Hidden layer activations (8x8 grid)
    draw_box(3, 19, 12, 12, "Hidden");
    draw_hidden_activations(4, 21, nn);
    GOTO(13, 20);
    FG_RGB(80, 80, 100);
    printf("%d neurons", HIDDEN_SIZE);
    printf(RESET);

    // Weight features (what top neurons look for)
    draw_box(3, 32, 12, 40, "Top Neuron Weights");
    draw_weight_features(5, 34, nn);

    // ── Row 2: Output probabilities + Stats ──

    // Output bars
    draw_box(16, 2, 13, 40, "Output Probabilities");
    draw_output_bars(17, 4, nn, st->last_label);

    GOTO(28, 4);
    if (st->last_correct)
        { FG_RGB(0, 255, 100); printf("✅ Correct!   "); }
    else
        { FG_RGB(255, 80, 80); printf("❌ Wrong (pred %d, actual %d)", st->last_pred, st->last_label); }
    printf(RESET);

    // Stats panel
    draw_box(16, 43, 13, 30, "Training");
    GOTO(17, 45);
    double acc = st->total > 0 ? (double)st->correct / st->total * 100 : 0;
    printf("Accuracy: " BOLD);
    if (acc > 93) FG_RGB(0, 255, 100);
    else if (acc > 85) FG_RGB(255, 200, 0);
    else FG_RGB(255, 80, 80);
    printf("%.2f%%" RESET, acc);

    GOTO(18, 45);
    printf("Loss:     " BOLD "%.4f" RESET, st->running_loss);

    GOTO(19, 45);
    printf("Learn rate: %.3f", LEARN_RATE);

    GOTO(20, 45);
    printf("Correct: %d/%d", st->correct, st->total);

    GOTO(21, 45);
    if (st->test_acc > 0) {
        printf("Test acc: " BOLD);
        FG_RGB(100, 200, 255);
        printf("%.2f%%" RESET, st->test_acc);
    }

    // Progress bar
    GOTO(23, 45);
    double prog = st->total_samples > 0 ? (double)st->sample_idx / st->total_samples : 0;
    int bar_w = 24;
    int filled = (int)(prog * bar_w);
    FG_RGB(100, 200, 255);
    for (int i = 0; i < bar_w; i++)
        printf(i < filled ? "█" : "░");
    printf(" %.0f%%", prog * 100);
    printf(RESET);

    // Epoch history sparklines
    if (st->epochs_done > 0) {
        GOTO(25, 45);
        draw_sparkline(25, 45, st->epoch_accs, st->epochs_done, 3, "Acc trend:");
    }

    // Per-digit accuracy (confusion summary)
    if (st->total > 5000) {
        draw_confusion(16, 74, st);
    }

    // ── Speed indicator ──
    GOTO(30, 2);
    FG_RGB(80, 80, 100);
    printf("Samples/sec: ~%d  │  Press Ctrl+C to stop",
           st->total > 0 ? (int)(st->total / ((double)(clock()) / CLOCKS_PER_SEC + 0.001)) : 0);
    printf(RESET);

    fflush(stdout);
}

int main() {
    signal(SIGINT, handle_sigint);
    get_terminal_size();
    srand(time(NULL));

    // Setup terminal
    printf(HIDE_CURSOR);
    printf(CLEAR);

    // Load data
    printf(HOME "Loading MNIST...");
    fflush(stdout);

    Sample *train = malloc(TRAIN_SIZE * sizeof(Sample));
    Sample *test  = malloc(TEST_SIZE * sizeof(Sample));
    if (!train || !test) { printf("OOM!\n"); return 1; }

    int n_train = load_images("data/train-images-idx3-ubyte", train, TRAIN_SIZE);
    load_labels("data/train-labels-idx1-ubyte", train, TRAIN_SIZE);
    int n_test = load_images("data/t10k-images-idx3-ubyte", test, TEST_SIZE);
    load_labels("data/t10k-labels-idx1-ubyte", test, TEST_SIZE);

    if (n_train == 0) {
        printf(SHOW_CURSOR "\nMNIST not found! Run ./download_mnist.sh\n");
        return 1;
    }

    // Initialize
    Network *nn = malloc(sizeof(Network));
    init_network(nn);

    Stats st = {0};
    st.total_samples = n_train;

    printf(CLEAR);

    // ── Training with visualization ──
    int frame = 0;
    for (int epoch = 0; epoch < EPOCHS && running; epoch++) {
        st.epoch = epoch + 1;
        st.correct = 0;
        st.total = 0;
        st.running_loss = 0;
        memset(st.confusion, 0, sizeof(st.confusion));

        // Shuffle
        for (int i = n_train - 1; i > 0; i--) {
            int j = rand() % (i + 1);
            Sample tmp = train[i]; train[i] = train[j]; train[j] = tmp;
        }

        for (int i = 0; i < n_train && running; i++) {
            forward(nn, train[i].pixels);

            // Stats
            double p = nn->output[train[i].label];
            if (p < 1e-10) p = 1e-10;
            double loss = -log(p);
            st.running_loss = st.running_loss * 0.99 + loss * 0.01;

            int pred = 0;
            for (int k = 1; k < OUTPUT_SIZE; k++)
                if (nn->output[k] > nn->output[pred]) pred = k;

            st.last_pred = pred;
            st.last_label = train[i].label;
            st.last_correct = (pred == train[i].label);
            if (st.last_correct) st.correct++;
            st.total++;
            st.sample_idx = i + 1;
            st.confusion[train[i].label][pred]++;

            backward(nn, train[i].pixels, train[i].label);

            // Draw every 50 samples (fast enough to be smooth)
            frame++;
            if (frame % 50 == 0) {
                draw_frame(nn, train[i].pixels, &st);
            }
        }

        // End-of-epoch test
        int tc = 0;
        for (int i = 0; i < n_test; i++) {
            forward(nn, test[i].pixels);
            int pred = 0;
            for (int k = 1; k < OUTPUT_SIZE; k++)
                if (nn->output[k] > nn->output[pred]) pred = k;
            if (pred == test[i].label) tc++;
        }
        st.test_acc = 100.0 * tc / n_test;
        st.epoch_accs[st.epochs_done] = st.test_acc;
        st.epoch_losses[st.epochs_done] = st.running_loss;
        st.epochs_done++;

        // Draw final frame for epoch
        draw_frame(nn, train[0].pixels, &st);
    }

    // ── Final showcase ──
    printf(CLEAR);
    printf(HOME);
    printf("\n");
    FG_RGB(100, 200, 255);
    printf(BOLD "  ╔══════════════════════════════════════════════╗\n");
    printf("  ║   🧠 Training Complete!                      ║\n");
    printf("  ╠══════════════════════════════════════════════╣\n");
    printf(RESET);
    for (int e = 0; e < st.epochs_done; e++) {
        printf("  ║  Epoch %d: test accuracy = ", e + 1);
        if (st.epoch_accs[e] > 93) FG_RGB(0, 255, 100);
        else if (st.epoch_accs[e] > 85) FG_RGB(255, 200, 0);
        else FG_RGB(255, 80, 80);
        printf(BOLD "%5.2f%%" RESET, st.epoch_accs[e]);
        int spaces = 19 - (e >= 9 ? 1 : 0);
        for (int s = 0; s < spaces; s++) printf(" ");
        printf("║\n");
    }
    FG_RGB(100, 200, 255);
    printf(BOLD "  ╠══════════════════════════════════════════════╣\n");
    printf("  ║  Final: %.2f%%  (%d/%d correct)      ║\n", st.test_acc, (int)(st.test_acc * n_test / 100), n_test);
    printf("  ╚══════════════════════════════════════════════╝\n" RESET);

    // Show 5 random test predictions
    printf("\n  Sample predictions:\n\n");
    for (int t = 0; t < 5; t++) {
        int idx = rand() % n_test;
        forward(nn, test[idx].pixels);
        int pred = 0;
        for (int k = 1; k < OUTPUT_SIZE; k++)
            if (nn->output[k] > nn->output[pred]) pred = k;

        printf("  ");
        // Mini digit (7x7)
        for (int y = 0; y < 7; y++) {
            if (y > 0) printf("  ");
            for (int x = 0; x < 7; x++) {
                double avg = 0;
                for (int dy = 0; dy < 4; dy++)
                    for (int dx = 0; dx < 4; dx++)
                        avg += test[idx].pixels[(y*4+dy)*28 + x*4+dx];
                avg /= 16.0;
                int br = (int)(avg * 255);
                FG_RGB(br, br, br);
                printf(avg > 0.3 ? "█" : avg > 0.1 ? "░" : " ");
            }
            printf(RESET);
            if (y == 2) printf("  → predicted: " BOLD "%d" RESET, pred);
            if (y == 3) printf("     actual:   " BOLD "%d" RESET, test[idx].label);
            if (y == 4) printf("     conf:     %.1f%%", nn->output[pred] * 100);
            if (y == 5) printf("     %s", pred == test[idx].label ? "✅" : "❌");
            printf("\n");
        }
        printf("\n");
    }

    printf(SHOW_CURSOR);
    free(nn); free(train); free(test);
    return 0;
}
