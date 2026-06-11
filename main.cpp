#include <algorithm>
#include <array>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "Neuron.hpp"

using namespace nn;

[[nodiscard]] static std::vector<std::pair<std::array<double, INPUT_SIZE>, double>>
load_training_data(const std::string& filename) {
    std::vector<std::pair<std::array<double, INPUT_SIZE>, double>> data;
    std::ifstream file(filename);
    if (!file) {
        std::cerr << "Error opening training data file: " << filename << '\n';
        return {};
    }

    std::string line;
    while (std::getline(file, line)) {
        if (line.empty()) continue;

        std::stringstream ss(line);
        std::array<double, INPUT_SIZE> board {};
        std::string val;

        for (std::size_t i = 0; i < INPUT_SIZE; ++i) {
            std::getline(ss, val, ',');
            board[i] = std::stod(val);
        }

        std::getline(ss, val, ',');
        double target;
        if (val == "X") target = 1.0;
        else if (val == "O") target = 0.0;
        else {
            std::cerr << "Unexpected outcome tag: " << val << '\n';
            continue;   // skip malformed line
        }

        data.emplace_back(board, target);
    }

    file.close();

    return data;
}

int main() {
    constexpr double learning_rate = 0.0001;
    constexpr double mse_threshold = 0.0000000001;
    constexpr int epochs = 100;
    constexpr int runs_per_epoch = 1000;

    auto training_data = load_training_data("training_data.csv");
    std::cout << "Loaded " << training_data.size() << " samples.\n";

    Neuron neuron(RELU);
//    Neuron neuron(SIGMOID);

    std::random_device rd;
    std::mt19937 gen(rd());

    std::cout << "\nLearning rate: " << learning_rate << "\n"
        << "MSE threshold: " << mse_threshold << "\n"
        << "Epochs: " << epochs << "\n"
        << "Runs per epoch: " << runs_per_epoch << "\n\n";

    for (int epoch = 1; epoch <= epochs; ++epoch) {
        double total_mse = 0.0;

        std::shuffle(training_data.begin(), training_data.end(), gen);  // moved here
        for (int run = 0; run < runs_per_epoch; ++run) {
            for (const auto& [board, target] : training_data) {
                neuron.update(board, target, learning_rate);
                total_mse += neuron.mse(board, target);
            }
        }

        const double avg_mse = total_mse / (runs_per_epoch * training_data.size());

        if (epoch % 10 == 0 || avg_mse < mse_threshold) {
            std::cout << std::fixed << std::setprecision(18);
            std::cout << "Epoch " << epoch << ", Avg MSE: " << avg_mse << '\n';
        }

        if (avg_mse < mse_threshold) {
            std::cout << "Converged at epoch " << epoch << "\n";
            break;
        }
    }

    std::cout << "\nFinal results:\n";
    neuron.print();

    if (!true) {
        std::cout << "\nTesting on training data:\n";
        for (const auto& [board, target] : training_data) {
            double output = neuron.activate(board);
            std::cout << std::fixed << std::setprecision(18);
            std::cout << "Target: " << target << ", Output: " << output << '\n';
        }
    }

    return 0;
}