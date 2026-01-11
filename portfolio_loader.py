import numpy as np
import matplotlib.pyplot as plt

class PortfolioProblem:
    def __init__(self, port_file, benchmark_file=None):
        self.port_file = port_file
        self.benchmark_file = benchmark_file
        self.num_assets = 0
        self.means = []
        self.std_devs = []
        self.cov_matrix = None
        self.benchmark_data = []
        
        # Load the data immediately
        self._load_data()
        if benchmark_file:
            self._load_benchmark()

    def _load_data(self):
        """Parses the portX.txt format"""
        with open(self.port_file, 'r') as f:
            lines = [l.strip() for l in f.readlines() if l.strip()]
        
        # Line 1: Number of assets
        self.num_assets = int(lines[0])
        
        # Next N lines: Mean and Std Dev for each asset
        self.means = np.zeros(self.num_assets)
        self.std_devs = np.zeros(self.num_assets)
        
        for i in range(self.num_assets):
            parts = lines[i+1].split()
            self.means[i] = float(parts[0])
            self.std_devs[i] = float(parts[1])
            
        # Initialize Correlation Matrix with 1s on diagonal
        corr_matrix = np.eye(self.num_assets)
        
        # Remaining lines: Correlations i, j, corr_value
        # Note: The file uses 1-based indexing, Python uses 0-based.
        start_idx = self.num_assets + 1
        for line in lines[start_idx:]:
            parts = line.split()
            if len(parts) >= 3:
                i, j = int(parts[0]) - 1, int(parts[1]) - 1
                corr = float(parts[2])
                corr_matrix[i, j] = corr
                corr_matrix[j, i] = corr # Symmetric
        
        # CONVERT TO COVARIANCE MATRIX
        # Cov(i,j) = rho_ij * sigma_i * sigma_j
        self.cov_matrix = np.zeros((self.num_assets, self.num_assets))
        for i in range(self.num_assets):
            for j in range(self.num_assets):
                self.cov_matrix[i, j] = corr_matrix[i, j] * self.std_devs[i] * self.std_devs[j]

    def _load_benchmark(self):
        """Parses the portefX.txt (Efficient Frontier) format"""
        with open(self.benchmark_file, 'r') as f:
            lines = f.readlines()
        
        # Format: Mean Return, Variance
        for line in lines:
            parts = line.split()
            if len(parts) >= 2:
                # Store as (Risk/Variance, Return) to match X-Y plotting standard
                # The file is: Mean_Return, Variance
                # Requirement: x=Variance, y=Return
                self.benchmark_data.append((float(parts[1]), float(parts[0])))
        
        self.benchmark_data = np.array(self.benchmark_data)

    def evaluate(self, weights):
        """
        Calculates the two objectives for a given set of weights.
        1. Return (Maximize) -> We will return negative because solvers usually Minimize
        2. Risk (Minimize)
        """
        weights = np.array(weights)
        
        # Objective 1: Portfolio Return = sum(w_i * mean_i)
        port_return = np.sum(weights * self.means)
        
        # Objective 2: Portfolio Variance (Risk) = w.T * Cov * w
        port_risk = np.dot(weights.T, np.dot(self.cov_matrix, weights))
        
        return port_return, port_risk

# --- VERIFICATION SCRIPT ---
if __name__ == "__main__":
    # Initialize with Problem 1
    problem = PortfolioProblem('data/port1.txt', 'data/portef1.txt')
    
    print(f"Loaded Problem 1 with {problem.num_assets} assets.")
    
    # 1. Generate 5000 RANDOM portfolios to see where they fall
    rand_risks = []
    rand_returns = []
    
    for _ in range(5000):
        # Generate random weights summing to 1
        w = np.random.random(problem.num_assets)
        w = w / np.sum(w)
        
        ret, risk = problem.evaluate(w)
        rand_returns.append(ret)
        rand_risks.append(risk)
        
    # 2. Plot Benchmark vs Random
    plt.figure(figsize=(10, 6))
    
    # Plot Benchmark (Efficient Frontier)
    if len(problem.benchmark_data) > 0:
        plt.plot(problem.benchmark_data[:,0], problem.benchmark_data[:,1], 
                 'r-', linewidth=2, label='True Efficient Frontier (Benchmark)')
        
    # Plot Random Guess
    plt.scatter(rand_risks, rand_returns, s=1, c='blue', alpha=0.5, label='Random Portfolios')
    
    plt.xlabel('Risk (Variance)')
    plt.ylabel('Return (Mean)')
    plt.title('Portfolio Optimization: Random Search vs Benchmark')
    plt.legend()
    plt.grid(True)

    plt.show()
