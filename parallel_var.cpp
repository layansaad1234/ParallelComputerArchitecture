/*
 * ARTI 503 - Stage 3
 * OpenMP parallel Monte Carlo simulation for one-year Value at Risk (VaR).
 *
 * The random-number generation and sorting steps remain sequential.
 * The scenario valuation and loss-aggregation loop is parallelized with OpenMP.
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>

const double INITIAL_INVESTMENT = 10000.0;
const double EXPECTED_RETURN = 0.08;
const double VOLATILITY = 0.20;
const double CONFIDENCE_LEVEL = 0.95;
const unsigned int SEED = 10;
const int REPETITIONS = 3;
const int SIZES[] = {10000, 100000, 1000000};

struct Results {
    double meanFinalValue;
    double meanReturnPercent;
    double meanProfitOrLoss;
    double var95;
    double probabilityOfLossPercent;
    double executionTimeSeconds;
};

Results runSimulation(int n) {
    // The timer covers random-number generation, parallel simulation,
    // sorting, and calculation of the outputs.
    auto start = std::chrono::steady_clock::now();

    // Preserve Stage 1's random-number sequence by generating returns
    // sequentially with the same generator, seed, and distribution.
    std::mt19937 generator(SEED);
    std::normal_distribution<double> returnDistribution(
        EXPECTED_RETURN, VOLATILITY
    );

    std::vector<double> annualReturns(n);
    for (int i = 0; i < n; ++i) {
        annualReturns[i] = std::max(-1.0, returnDistribution(generator));
    }

    // Each scenario writes to its own losses[i] element.
    // The reduction clause safely combines the thread-local sums and counts.
    std::vector<double> losses(n);
    double totalLoss = 0.0;
    int lossCount = 0;

    #pragma omp parallel for schedule(static) reduction(+:totalLoss, lossCount)
    for (int i = 0; i < n; ++i) {
        double finalValue = INITIAL_INVESTMENT * (1.0 + annualReturns[i]);
        double profitOrLoss = finalValue - INITIAL_INVESTMENT;
        double loss = -profitOrLoss;

        losses[i] = loss;
        totalLoss += loss;
        if (loss > 0.0) {
            ++lossCount;
        }
    }

    // Sorting remains sequential, as required by the Stage 1 plan.
    std::sort(losses.begin(), losses.end());

    // Nearest-rank method: index = ceil(0.95 * n) - 1.
    int rank = static_cast<int>(std::ceil(CONFIDENCE_LEVEL * n));
    double var95 = losses[rank - 1];
    double meanLoss = totalLoss / n;

    auto end = std::chrono::steady_clock::now();
    double executionTime = std::chrono::duration<double>(end - start).count();

    Results results;
    results.meanFinalValue = INITIAL_INVESTMENT - meanLoss;
    results.meanReturnPercent = (-meanLoss / INITIAL_INVESTMENT) * 100.0;
    results.meanProfitOrLoss = -meanLoss;
    results.var95 = var95;
    results.probabilityOfLossPercent = (static_cast<double>(lossCount) / n) * 100.0;
    results.executionTimeSeconds = executionTime;
    return results;
}

int main(int argc, char* argv[]) {
    try {
        // Usage: ./parallel_var [N] [number_of_threads]
        // If N is omitted, the program runs all Stage 1 problem sizes.
        bool singleSize = (argc >= 2);
        int selectedSize = 0;
        int numThreads = omp_get_max_threads();

        if (singleSize) {
            selectedSize = std::stoi(argv[1]);
            if (selectedSize <= 0) {
                throw std::invalid_argument("N must be a positive integer.");
            }
        }

        if (argc >= 3) {
            numThreads = std::stoi(argv[2]);
            if (numThreads <= 0) {
                throw std::invalid_argument("The number of threads must be positive.");
            }
        }

        if (argc > 3) {
            throw std::invalid_argument(
                "Usage: ./parallel_var [N] [number_of_threads]"
            );
        }

        omp_set_num_threads(numThreads);

        std::cout << std::fixed << std::setprecision(6);
        std::cout << "Parallel Monte Carlo Simulation - Annual VaR\n";
        std::cout << "Initial investment: " << INITIAL_INVESTMENT << " SAR\n";
        std::cout << "Expected annual return: " << EXPECTED_RETURN * 100 << "%\n";
        std::cout << "Annual volatility: " << VOLATILITY * 100 << "%\n";
        std::cout << "Confidence level: " << CONFIDENCE_LEVEL * 100 << "%\n";
        std::cout << "Fixed seed: " << SEED
                  << " | Repetitions: " << REPETITIONS << "\n";
        std::cout << "Number of threads: " << numThreads << "\n";
        std::cout << "Note: returns below -100% are limited to -100%.\n";

        if (singleSize) {
            double totalTime = 0.0;
            std::cout << "\nProblem size N = " << selectedSize << "\n";

            for (int repetition = 1; repetition <= REPETITIONS; ++repetition) {
                Results r = runSimulation(selectedSize);
                totalTime += r.executionTimeSeconds;

                std::cout << "Run " << repetition
                          << " | Mean final value: " << r.meanFinalValue
                          << " | Mean return: " << r.meanReturnPercent << "%"
                          << " | Mean profit/loss: " << r.meanProfitOrLoss
                          << " | VaR 95%: " << r.var95
                          << " | Probability of loss: "
                          << r.probabilityOfLossPercent << "%"
                          << " | Time: " << r.executionTimeSeconds << " s\n";
            }

            std::cout << "Average execution time: "
                      << totalTime / REPETITIONS << " s\n";
        } else {
            for (int n : SIZES) {
                double totalTime = 0.0;
                std::cout << "\nProblem size N = " << n << "\n";

                for (int repetition = 1; repetition <= REPETITIONS; ++repetition) {
                    Results r = runSimulation(n);
                    totalTime += r.executionTimeSeconds;

                    std::cout << "Run " << repetition
                              << " | Mean final value: " << r.meanFinalValue
                              << " | Mean return: " << r.meanReturnPercent << "%"
                              << " | Mean profit/loss: " << r.meanProfitOrLoss
                              << " | VaR 95%: " << r.var95
                              << " | Probability of loss: "
                              << r.probabilityOfLossPercent << "%"
                              << " | Time: " << r.executionTimeSeconds << " s\n";
                }

                std::cout << "Average execution time: "
                          << totalTime / REPETITIONS << " s\n";
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
