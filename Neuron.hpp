#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <random>
#include <string_view>

#ifdef __AVX512F__
#include <immintrin.h>
#endif

namespace nn {

	enum activation_function { SIGMOID, RELU, LEAKY_RELU, TANH };
	inline constexpr double LEAKY_RELU_ALPHA = 0.01;

	inline constexpr std::size_t INPUT_SIZE = 9;
	inline constexpr std::size_t PADDED_SIZE = 16;   // next multiple of 8 >= INPUT_SIZE

	[[nodiscard]] inline double activation(activation_function func, double x) noexcept {
		switch (func) {
			case SIGMOID: return 1.0 / (1.0 + std::exp(-x));
			case RELU:    return std::max(0.0, x);
			case LEAKY_RELU: return x > 0.0 ? x : LEAKY_RELU_ALPHA * x;
			case TANH:    return std::tanh(x);
		}
		return 1.0 / (1.0 + std::exp(-x));
	}

	[[nodiscard]] inline double activation_derivative(activation_function func, double activation_output) noexcept {
		switch (func) {
			case SIGMOID: return activation_output * (1.0 - activation_output);
			case RELU:    return activation_output > 0.0 ? 1.0 : 0.0;
			case LEAKY_RELU: return activation_output > 0.0 ? 1.0 : LEAKY_RELU_ALPHA;
			case TANH:    return 1.0 - activation_output * activation_output;
		}
		return activation_output * (1.0 - activation_output);
	}

	// -------------------------------------------------------------------------
	// Neuron
	//
	// alignas(64) on the struct guarantees 64-byte alignment of every instance.
	// C++17 §21.6.2 guarantees ::operator new respects over-aligned types, so
	// std::vector<Neuron> is safe without a custom allocator.
	//
	// weights is a raw double[PADDED_SIZE] array aligned to 64 bytes — the
	// padding slots (indices INPUT_SIZE..PADDED_SIZE-1) are zero-initialised
	// and never written, so they contribute zero to any dot product.
	//
	// The AVX-512 forward and backward paths load/store directly from weights[]
	// without a copy.  Only the input buffer requires a local aligned copy since
	// std::array has no alignment guarantee.
	// -------------------------------------------------------------------------
	struct alignas(64) Neuron {
		alignas(64) double weights[PADDED_SIZE] = {};
		double              bias = 0.0;
		activation_function activation_func = SIGMOID;

		explicit Neuron(activation_function func = SIGMOID)
			: bias { 0.0 }
			, activation_func { func }
		{
			static std::mt19937 gen { std::random_device{}() };
			std::uniform_real_distribution<double> dist { -0.5, 0.5 };

			bias = dist(gen);
			for (std::size_t i = 0; i < INPUT_SIZE; ++i)
				weights[i] = dist(gen);
			// weights[INPUT_SIZE..PADDED_SIZE-1] remain zero — padding lanes
		}

		// ── Forward pass ─────────────────────────────────────────────────────
		[[nodiscard]] double activate(const std::array<double, INPUT_SIZE>& inputs) const noexcept {
#ifdef __AVX512F__
			// weights[] is 64-byte aligned — direct load, no copy.
			// inputs is std::array with no alignment guarantee — local copy required.
			alignas(64) double x_local[PADDED_SIZE] = {};
			for (std::size_t i = 0; i < INPUT_SIZE; ++i)
				x_local[i] = inputs[i];

			const __m512d w = _mm512_load_pd(weights);
			const __m512d x = _mm512_load_pd(x_local);
			const double  sum = _mm512_reduce_add_pd(_mm512_mul_pd(w, x))
				+ weights[8] * x_local[8]   // 9th element scalar
				+ bias;

			return activation(activation_func, sum);
#else
			double sum = bias;
			for (std::size_t i = 0; i < INPUT_SIZE; ++i)
				sum += weights[i] * inputs[i];
			return activation(activation_func, sum);
#endif
		}

		// ── Loss (MSE for a single sample) ───────────────────────────────────
		[[nodiscard]] double mse(const std::array<double, INPUT_SIZE>& inputs,
			double target) const noexcept {
			const double error = activate(inputs) - target;
			return error * error;
		}

		// ── Gradient-descent weight update ───────────────────────────────────
		void update(const std::array<double, INPUT_SIZE>& inputs,
			double target,
			double learning_rate) noexcept {
			const double output = activate(inputs);
			const double delta = (output - target)
				* activation_derivative(activation_func, output);

			bias -= learning_rate * delta;

#ifdef __AVX512F__
			alignas(64) double x_local[PADDED_SIZE] = {};
			for (std::size_t i = 0; i < INPUT_SIZE; ++i)
				x_local[i] = inputs[i];

			// Direct load from aligned weights[], store result back directly.
			const __m512d lr_delta = _mm512_set1_pd(learning_rate * delta);
			const __m512d new_w = _mm512_sub_pd(
				_mm512_load_pd(weights),
				_mm512_mul_pd(lr_delta, _mm512_load_pd(x_local)));
			_mm512_store_pd(weights, new_w);

			weights[8] -= learning_rate * delta * inputs[8];   // 9th element scalar
#else
			for (std::size_t i = 0; i < INPUT_SIZE; ++i)
				weights[i] -= learning_rate * delta * inputs[i];
#endif
		}

		[[nodiscard]] std::string_view activation_name() const noexcept
		{
			switch (activation_func) {
				case SIGMOID:    return "Sigmoid";
				case RELU:       return "ReLU";
				case LEAKY_RELU: return "Leaky ReLU";
				case TANH:       return "Tanh";
			}
			return "Unknown";
		}

		// ── Diagnostic print ─────────────────────────────────────────────────
		void print() const {
			std::cout << "Activation: " << activation_name() << '\n';
			std::cout << "Bias   : " << bias << '\n';
			std::cout << "Weights:\n";
			for (std::size_t i = 0; i < INPUT_SIZE; ++i)
				std::cout << "\tw[" << i << "] = " << weights[i] << '\n';
			std::cout << '\n';
		}
	};

} // namespace nn