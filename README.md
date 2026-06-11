# Perceptron Tic-Tac-Toe

A single sigmoid neuron achieves 100% classification accuracy on terminal tic-tac-toe positions (X-wins vs O-wins, draws excluded).

## Results

- 942 samples (626 X-wins, 316 O-wins)
- Converges in ~20 epochs
- 100% accuracy

## Build

cl /EHsc /O2 /std:c++17 /arch:AVX512 main.cpp /Fe:perceptron.exe

## Run

perceptron.exe

## Paper

See paper.tex for the full write-up.