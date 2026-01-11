import numpy as np
import random
import matplotlib.pyplot as plt
from portfolio_loader import PortfolioProblem # Import your previous class

# --- CONFIGURATION ---
POPULATION_SIZE = 100
GENERATIONS = 1000
MUTATION_RATE = 0.1

class Individual:
    def __init__(self, num_assets):
        self.genes = np.random.random(num_assets)
        self.genes = self.genes / np.sum(self.genes) # Normalize to sum to 1
        self.return_val = 0
        self.risk_val = 0
        self.rank = 0
        self.crowding_distance = 0

    def evaluate(self, problem):
        # Need to MAXIMIZE return and MINIMIZE risk.
        # NSGA-II usually minimizes, so we will minimize (-Return) and (Risk)
        r, v = problem.evaluate(self.genes)
        self.return_val = r
        self.risk_val = v
        # Objectives: [Minimize Risk, Minimize Neg_Return]
        return [self.risk_val, -self.return_val] 

def fast_non_dominated_sort(population):
    fronts = [[]]
    for p in population:
        p.domination_count = 0
        p.dominated_solutions = []
        for q in population:
            p_objs = [p.risk_val, -p.return_val]
            q_objs = [q.risk_val, -q.return_val]
            
            # Check if p dominates q
            # (p is better or equal in all, and strictly better in at least one)
            if (p_objs[0] <= q_objs[0] and p_objs[1] <= q_objs[1]) and \
               (p_objs[0] < q_objs[0] or p_objs[1] < q_objs[1]):
                p.dominated_solutions.append(q)
            # Check if q dominates p
            elif (q_objs[0] <= p_objs[0] and q_objs[1] <= p_objs[1]) and \
                 (q_objs[0] < p_objs[0] or q_objs[1] < p_objs[1]):
                p.domination_count += 1
        
        if p.domination_count == 0:
            p.rank = 0
            fronts[0].append(p)
            
    i = 0
    while len(fronts[i]) > 0:
        next_front = []
        for p in fronts[i]:
            for q in p.dominated_solutions:
                q.domination_count -= 1
                if q.domination_count == 0:
                    q.rank = i + 1
                    next_front.append(q)
        i += 1
        fronts.append(next_front)
    
    return fronts[:-1] # Remove empty last front

def calculate_crowding_distance(front):
    if len(front) == 0: return
    l = len(front)
    for p in front:
        p.crowding_distance = 0
    
    # For each objective (Risk and Neg_Return)
    for m in range(2):
        # Sort by objective m
        if m == 0:
            front.sort(key=lambda x: x.risk_val)
        else:
            front.sort(key=lambda x: -x.return_val) # Sort by neg_return
        
        # Boundary points get infinite distance (keep them!)
        front[0].crowding_distance = float('inf')
        front[l-1].crowding_distance = float('inf')
        
        # Objective range
        obj_min = getattr(front[0], 'risk_val' if m==0 else 'return_val')
        obj_max = getattr(front[l-1], 'risk_val' if m==0 else 'return_val')
        
        if m == 1: # Swap because we sorted differently
            obj_min, obj_max = obj_max, obj_min
            
        if obj_max - obj_min == 0: continue

        for i in range(1, l-1):
            if m == 0:
                dist = (front[i+1].risk_val - front[i-1].risk_val)
            else:
                dist = (-front[i+1].return_val - (-front[i-1].return_val))
                
            front[i].crowding_distance += dist / (obj_max - obj_min)

def crossover(parent1, parent2):
    # Arithmetic Crossover (preserves sum=1 constraint)
    child = Individual(len(parent1.genes))
    alpha = random.random()
    child.genes = alpha * parent1.genes + (1-alpha) * parent2.genes
    return child

def mutate(individual):
    # Add noise then re-normalize
    if random.random() < MUTATION_RATE:
        idx = random.randint(0, len(individual.genes)-1)
        noise = np.random.normal(0, 0.1)
        individual.genes[idx] += noise
        individual.genes = np.clip(individual.genes, 0, 1) # Keep positive
        individual.genes = individual.genes / np.sum(individual.genes) # Re-normalize

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    # Load Problem
    problem = PortfolioProblem('data/port1.txt', 'data/portef1.txt')
    
    # 1. Initialize Population
    population = [Individual(problem.num_assets) for _ in range(POPULATION_SIZE)]
    for p in population: p.evaluate(problem)
    
    print(f"Starting evolution for {GENERATIONS} generations...")
    
    for gen in range(GENERATIONS):
        # Create Offspring
        offspring = []
        while len(offspring) < POPULATION_SIZE:
            # Tournament Selection
            p1, p2 = random.choice(population), random.choice(population)
            parent1 = p1 if p1.rank < p2.rank else p2
            p3, p4 = random.choice(population), random.choice(population)
            parent2 = p3 if p3.rank < p4.rank else p4
            
            child = crossover(parent1, parent2)
            mutate(child)
            child.evaluate(problem)
            offspring.append(child)
            
        # Merge and Sort
        combined_pop = population + offspring
        fronts = fast_non_dominated_sort(combined_pop)
        
        # Construct Next Generation
        population = []
        for front in fronts:
            calculate_crowding_distance(front)
            # Sort by rank (implied) then crowding distance (descending)
            front.sort(key=lambda x: x.crowding_distance, reverse=True)
            
            for p in front:
                if len(population) < POPULATION_SIZE:
                    population.append(p)
                else:
                    break
            if len(population) >= POPULATION_SIZE:
                break
        
        if gen % 10 == 0:
            print(f"Generation {gen} complete. Best Front Size: {len(fronts[0])}")

    # --- FINAL PLOTTING ---
    final_risks = [p.risk_val for p in population]
    final_returns = [p.return_val for p in population]
    
    plt.figure(figsize=(10, 6))
    
    # Plot Benchmark
    if len(problem.benchmark_data) > 0:
        plt.plot(problem.benchmark_data[:,0], problem.benchmark_data[:,1], 
                 'r-', linewidth=2, label='True Efficient Frontier')
        
    # Plot Our Solution
    plt.scatter(final_risks, final_returns, c='green', label='Final Population (NSGA-II)')
    plt.xlabel('Risk (Variance)')
    plt.ylabel('Return (Mean)')
    plt.title('NSGA-II Optimization Results')
    plt.legend()
    plt.grid(True)

    plt.show()
