# Multi-Objective Portfolio Optimization using NSGA-II

This repository contains a Computational Intelligence solution for the **Portfolio Optimization** problem, implemented in Python. The project applies the **Non-dominated Sorting Genetic Algorithm II (NSGA-II)** to find the optimal trade-off between Portfolio Risk (Variance) and Portfolio Return (Mean).

This work was submitted as part of the **COMP5012 Computational Intelligence** module.


## 📌 Problem Description
Portfolio optimization involves selecting the optimal distribution of assets to minimize risk while maximizing return. Since these are conflicting objectives, there is no single "best" solution. Instead, I seek for the **Pareto Optimal Frontier** (or Efficient Frontier).

* **Objective 1:** Maximize Expected Return
* **Objective 2:** Minimize Risk (Variance)
* **Constraint:** The sum of weights must equal 1.0 (Full investment).


## 📂 Project Structure

* `solver.py`: The main entry point. Contains the implementation of the NSGA-II algorithm (Selection, Crossover, Mutation, Fast Non-dominated Sort).
* `portfolio_loader.py`: A helper class that handles parsing the OR-Library data files and calculating the Covariance Matrix.
* `data/`: Contains the benchmark datasets (`port1.txt`, etc.) and the true efficient frontiers (`portef1.txt`) for verification.


## 💻 Usage

To run the optimizer on the standard dataset (e.g., `port1`), execute the `solver.py` script:

```bash
python solver.py