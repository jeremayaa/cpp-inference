#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <cmath>

// ---------- CSV helpers ----------
// Load time and signal from CSV: columns [time_s, signal_v2]
void load_signal_csv(const std::string& filename,
                     std::vector<float>& time,
                     std::vector<float>& signal) {
    std::ifstream infile(filename);
    if (!infile.is_open()) {
        std::cerr << "Error: cannot open " << filename << std::endl;
        std::exit(1);
    }

    std::string line;
    bool first = true;
    while (std::getline(infile, line)) {
        if (first) { // skip header
            first = false;
            continue;
        }
        if (line.empty()) continue;

        std::stringstream ss(line);
        std::string token;

        // time_s
        if (!std::getline(ss, token, ',')) continue;
        float t = std::stof(token);

        // signal_v2
        if (!std::getline(ss, token, ',')) continue;
        float s = std::stof(token);

        time.push_back(t);
        signal.push_back(s);
    }
}

// Load matrix from CSV (rows × cols) auto-detected from file
std::vector<std::vector<float>> load_matrix_csv(const std::string& filename) {
    std::ifstream infile(filename);
    if (!infile.is_open()) {
        std::cerr << "Error: cannot open " << filename << std::endl;
        std::exit(1);
    }

    std::vector<std::vector<float>> mat;
    std::string line;
    while (std::getline(infile, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string token;
        std::vector<float> row;
        while (std::getline(ss, token, ',')) {
            if (!token.empty()) {
                row.push_back(std::stof(token));
            }
        }
        if (!row.empty()) {
            mat.push_back(row);
        }
    }
    return mat;
}

// Load vector from CSV (single row or single column)
std::vector<float> load_vector_csv(const std::string& filename) {
    std::ifstream infile(filename);
    if (!infile.is_open()) {
        std::cerr << "Error: cannot open " << filename << std::endl;
        std::exit(1);
    }

    std::vector<float> vec;
    std::string line;
    bool multipleLines = false;

    // Read all lines and concatenate values
    while (std::getline(infile, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string token;
        while (std::getline(ss, token, ',')) {
            if (!token.empty()) {
                vec.push_back(std::stof(token));
            }
        }
        multipleLines = true;
    }

    return vec;
}

// ---------- Core math ----------

std::vector<std::vector<float>> conv1d_same_single_in(
    const std::vector<float>& x,
    const std::vector<std::vector<float>>& w,
    const std::vector<float>& b
) {
    // x: [T]
    // w: [C_out][K]
    // b: [C_out]
    // returns y: [C_out][T]
    int C_out = static_cast<int>(w.size());
    int K = static_cast<int>(w[0].size());
    int T = static_cast<int>(x.size());
    int pad = K / 2;

    std::vector<std::vector<float>> y(C_out, std::vector<float>(T, 0.0f));

    for (int c = 0; c < C_out; ++c) {
        for (int t = 0; t < T; ++t) {
            float acc = b[c];
            for (int k = 0; k < K; ++k) {
                int idx = t + k - pad;
                if (idx >= 0 && idx < T) {
                    acc += w[c][k] * x[idx];
                }
            }
            y[c][t] = acc;
        }
    }
    return y;
}

std::vector<float> conv1d_same_multi_in(
    const std::vector<std::vector<float>>& x,
    const std::vector<std::vector<float>>& w,
    float b
) {
    // x: [C_in][T]
    // w: [C_in][K]
    // b: scalar
    // returns y: [T]
    int C_in = static_cast<int>(x.size());
    int T = static_cast<int>(x[0].size());
    int K = static_cast<int>(w[0].size());
    int pad = K / 2;

    std::vector<float> y(T, 0.0f);

    for (int t = 0; t < T; ++t) {
        float acc = b;
        for (int c = 0; c < C_in; ++c) {
            for (int k = 0; k < K; ++k) {
                int idx = t + k - pad;
                if (idx >= 0 && idx < T) {
                    acc += w[c][k] * x[c][idx];
                }
            }
        }
        y[t] = acc;
    }
    return y;
}

inline float sigmoid(float z) {
    return 1.0f / (1.0f + std::exp(-z));
}

// Compress contiguous true segments to their center
std::vector<bool> keep_segment_centers(const std::vector<bool>& mask) {
    int T = static_cast<int>(mask.size());
    std::vector<bool> new_mask(T, false);

    int i = 0;
    while (i < T) {
        if (!mask[i]) {
            ++i;
            continue;
        }
        int start = i;
        while (i < T && mask[i]) {
            ++i;
        }
        int end = i - 1;  // inclusive
        int center = (start + end) / 2; // or (start+end+1)/2 for right bias
        new_mask[center] = true;
    }
    return new_mask;
}

// ---------- QRS detector ----------

void qrs_detector_cpp(
    const std::vector<float>& signal,
    const std::vector<std::vector<float>>& w1,
    const std::vector<float>& b1,
    const std::vector<std::vector<float>>& w2,
    const std::vector<float>& b2,
    float prob_threshold,
    std::vector<float>& prob_out,
    std::vector<bool>& mask_raw_out,
    std::vector<bool>& mask_center_out
) {
    int T = static_cast<int>(signal.size());
    int C_hidden = static_cast<int>(w1.size());

    // 1st conv + ReLU
    std::vector<std::vector<float>> h = conv1d_same_single_in(signal, w1, b1); // [C_hidden][T]
    for (int c = 0; c < C_hidden; ++c) {
        for (int t = 0; t < T; ++t) {
            if (h[c][t] < 0.0f) h[c][t] = 0.0f;
        }
    }

    // 2nd conv + sigmoid
    float b2_scalar = b2.empty() ? 0.0f : b2[0];
    std::vector<float> z = conv1d_same_multi_in(h, w2, b2_scalar); // [T]

    prob_out.resize(T);
    mask_raw_out.resize(T);
    for (int t = 0; t < T; ++t) {
        float p = sigmoid(z[t]);
        prob_out[t] = p;
        mask_raw_out[t] = (p >= prob_threshold);
    }

    mask_center_out = keep_segment_centers(mask_raw_out);
}

// ---------- main ----------

int main() {
    // 1) Load signal CSV (time_s, signal_v2)
    std::vector<float> time, signal;
    load_signal_csv("/Users/jeremiasz/st/dadm/ludb-model/record0_v2.csv", time, signal);

    int T = static_cast<int>(signal.size());
    std::cout << "Loaded signal with " << T << " samples." << std::endl;

    // 2) Load weights and biases
    std::vector<std::vector<float>> w1 = load_matrix_csv("/Users/jeremiasz/st/dadm/ludb-model/conv1_weight.csv");
    std::vector<float> b1 = load_vector_csv("/Users/jeremiasz/st/dadm/ludb-model/conv1_bias.csv");
    std::vector<std::vector<float>> w2 = load_matrix_csv("/Users/jeremiasz/st/dadm/ludb-model/conv2_weight.csv");
    std::vector<float> b2 = load_vector_csv("/Users/jeremiasz/st/dadm/ludb-model/conv2_bias.csv");

    int C_hidden = static_cast<int>(w1.size());
    int K1 = static_cast<int>(w1[0].size());
    int K2 = static_cast<int>(w2[0].size());

    std::cout << "w1: [" << C_hidden << " x " << K1 << "]" << std::endl;
    std::cout << "b1: [" << b1.size() << "]" << std::endl;
    std::cout << "w2: [" << w2.size() << " x " << K2 << "]" << std::endl;
    std::cout << "b2: [" << b2.size() << "]" << std::endl;

    // 3) Run detector
    std::vector<float> prob;
    std::vector<bool> mask_raw, mask_center;
    float prob_threshold = 0.5f;

    qrs_detector_cpp(signal, w1, b1, w2, b2,
                     prob_threshold,
                     prob, mask_raw, mask_center);

    // 4) Save output to CSV
    std::ofstream outfile("/Users/jeremiasz/st/dadm/ludb-model/qrs_output.csv");
    if (!outfile.is_open()) {
        std::cerr << "Error: cannot open qrs_output.csv for writing" << std::endl;
        return 1;
    }

    outfile << "time_s,signal_v2,prob,mask_raw,mask_center\n";
    for (int t = 0; t < T; ++t) {
        outfile << time[t] << ","
                << signal[t] << ","
                << prob[t] << ","
                << (mask_raw[t] ? 1 : 0) << ","
                << (mask_center[t] ? 1 : 0) << "\n";
    }

    outfile.close();
    std::cout << "Saved qrs_output.csv" << std::endl;

    return 0;
}
