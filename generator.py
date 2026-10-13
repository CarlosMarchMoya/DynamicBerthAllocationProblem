#!/usr/bin/env python3
"""
Generator for BAP instances with exponential arrival times.
For experiment23: minimizing waiting_time * priority.
"""

import numpy as np
import argparse
import os


class _LegacyRNG:
    """Same interface as np.random.Generator on top of NumPy's global RNG."""

    @staticmethod
    def integers(low, high):
        return np.random.randint(low, high)

    @staticmethod
    def exponential(scale):
        return np.random.exponential(scale)


def generate_instance_exponential(num_vessels, num_berths, seed=None, C=1.0, 
                                  handling_time_range=(10, 200),
                                  priority_range=(1, 10),
                                  legacy_rng=False):
    """
    Generate a BAP instance with exponential arrival times.
    
    Args:
        num_vessels: Number of vessels
        num_berths: Number of berths
        seed: Random seed for reproducibility
        C: Constant for lambda calculation (default 1.0)
        handling_time_range: (min, max) for handling times
        priority_range: (min, max) for priority values
        legacy_rng: draw from NumPy's global RNG seeded with np.random.seed(seed)
            instead of a local Generator. The test set of the paper was generated
            with this legacy RNG (python generator.py --test-set --num-instances 100
            --seed 42 --legacy-rng); the training and validation instances use the
            local Generator.
    
    Returns:
        str: Instance in JME text format
    """
    # Use a local Generator so instance generation is fully isolated from the
    # global NumPy random state.  np.random.seed() would reset the global state
    # and corrupt reproducibility of the training loop (PPO shuffling, etc.).
    if legacy_rng:
        np.random.seed(seed)
        rng = _LegacyRNG()
    else:
        rng = np.random.default_rng(seed)
    
    # Generate handling times for each vessel at each berth
    handling_times = []
    total_handling_time = 0
    
    for v in range(num_vessels):
        vessel_times = []
        for b in range(num_berths):
            h_time = int(rng.integers(handling_time_range[0], handling_time_range[1] + 1))
            vessel_times.append(h_time)
            total_handling_time += h_time
        handling_times.append(vessel_times)
    
    # Calculate lambda for exponential distribution
    # Mean inter-arrival = C * sum(handling_times) / (|B| * |V|**2)
    I = C * total_handling_time / (num_berths * num_vessels * num_vessels)
    lambda_exp = 1.0 / I
    
    # Generate arrival times using exponential distribution
    # First vessel arrives at time 0, then use exponential inter-arrival times
    arrival_times = [0]
    for v in range(1, num_vessels):
        inter_arrival = rng.exponential(1.0 / lambda_exp)
        arrival_times.append(arrival_times[-1] + inter_arrival)
    
    # Round arrival times to integers
    arrival_times = [int(round(t)) for t in arrival_times]
    
    # Generate priorities
    priorities = [int(rng.integers(priority_range[0], priority_range[1] + 1))
                  for _ in range(num_vessels)]
    
    # Build instance string in JME format
    lines = []
    lines.append(str(num_vessels))
    
    for v in range(num_vessels):
        vessel_id = v + 1
        arrival = arrival_times[v]
        handling_str = "[" + ", ".join(map(str, handling_times[v])) + "]"
        priority = priorities[v]
        
        # Format: vessel_id arrival 0 [handling_times] priority 0
        line = f"{vessel_id} {arrival} 0 {handling_str} {priority} 0"
        lines.append(line)
    
    lines.append(str(num_berths))
    
    return "\n".join(lines) + "\n"


def generate_dataset(output_dir, sizes, num_instances_per_size=10, C=1.0, seed_base=42 ,initial_index=0):
    """
    Generate a dataset of instances with varying sizes.
    
    Args:
        output_dir: Directory to save instances
        sizes: List of (num_vessels, num_berths) tuples
        num_instances_per_size: Number of instances per size configuration
        C: Constant for lambda calculation
        seed_base: Base seed for reproducibility
    """
    os.makedirs(output_dir, exist_ok=True)
    
    instance_count = 0
    
    for num_vessels, num_berths in sizes:
        for i in range(num_instances_per_size):
            instance_count += 1
            seed            = seed_base + instance_count
            
            instance_text = generate_instance_exponential(
                num_vessels=num_vessels,
                num_berths=num_berths,
                seed=seed,
                C=C
            )
            
            filename = f"instance_{initial_index + instance_count}_{num_vessels}v{num_berths}b.txt"
            filepath = os.path.join(output_dir, filename)
            
            with open(filepath, 'w') as f:
                f.write(instance_text)
            
            print(f"Generated: {filename}")
    
    print(f"\nTotal instances generated: {instance_count}")
    print(f"Saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description='Generate BAP instances with exponential arrival times'
    )
    parser.add_argument('--output', type=str, default='instances-small',
                       help='Output directory for instances')
    parser.add_argument('--C', type=float, default=1.0,
                       help='Constant C for lambda calculation (default: 1.0)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Base random seed (default: 42)')
    parser.add_argument('--train-set', action='store_true')
    parser.add_argument('--test-set', action='store_true',
                       help='Generate test set: Vessels={80,100,120}, Berths={5,10,15}, C={0.5,1,2}')
    parser.add_argument('--validation', action='store_true',
                       help='Generate validation set: (10v,3b) and (30v,5b), C={0.5,1,2}, fixed seed 9999')
    parser.add_argument('--legacy-rng', action='store_true',
                       help='Use the legacy global NumPy RNG (np.random.seed) with which the '
                            'test set of the paper was generated')
    parser.add_argument('--num-instances', type=int, default=1,
                       help='Number of instances to generate per (vessels, berths, C) combination '
                            'in the test set (default: 1)')

    args = parser.parse_args()

    # Auto-select output directory based on flag if user did not override
    if args.output == 'instances-small':
        if args.test_set:
            args.output = 'instances-test'
        elif args.validation:
            args.output = 'instances-validation'

    if args.train_set:
        size_train = [
            (10, 5), (10, 5), (30, 10), (30, 10)
        ]

        for C in [1, 2, 3]:
            generate_dataset(
                output_dir=args.output,
                sizes=size_train,
                num_instances_per_size=1,
                C=C,
                seed_base=args.seed + (C - 1) * len(size_train),
                initial_index = (C - 1) * len(size_train)
            )

        return

    if args.test_set:
        # Test set: Vessels={80,100,120}, Berths={5,10,15}, C={0.5,1,2}
        # Q instances per combination  →  3*3*3*Q instances total
        vessels_list = [80, 100, 120]
        berths_list  = [5, 10, 15]
        C_list       = [0.5, 1, 2]
        Q            = args.num_instances

        os.makedirs(args.output, exist_ok=True)
        instance_count = 0
        for num_vessels in vessels_list:
            for num_berths in berths_list:
                for C_val in C_list:
                    for q in range(Q):
                        instance_count += 1
                        seed = args.seed + instance_count
                        instance_text = generate_instance_exponential(
                            num_vessels=num_vessels,
                            num_berths=num_berths,
                            seed=seed,
                            C=C_val,
                            legacy_rng=args.legacy_rng
                        )
                        # Append replicate index only when Q > 1
                        rep_suffix = f"_r{q+1}" if Q > 1 else ""
                        filename = (
                            f"instance_{instance_count}"
                            f"_{num_vessels}v{num_berths}b"
                            f"_C{str(C_val).replace('.', '')}"
                            f"{rep_suffix}.txt"
                        )
                        filepath = os.path.join(args.output, filename)
                        with open(filepath, 'w') as f:
                            f.write(instance_text)
                        print(f"Generated: {filename}")

        print(f"\nTotal test instances generated: {instance_count}  "
              f"({len(vessels_list)*len(berths_list)*len(C_list)} combinations × {Q} instances)")
        print(f"Saved to: {args.output}")
        return

    if args.validation:
        # Validation set: same sizes as evaluation.
        configs = [(10, 3), (30, 5)]
        C_list  = [0.5, 1, 2]
        Q = 4  # Number of instances per configuration  
        VAL_SEED_BASE = 99999999

        os.makedirs(args.output, exist_ok=True)
        instance_count = 0
        for q in range(Q):
            for num_vessels, num_berths in configs:
                for C_val in C_list:
                    instance_count += 1
                    seed = VAL_SEED_BASE + instance_count
                    instance_text = generate_instance_exponential(
                        num_vessels=num_vessels,
                        num_berths=num_berths,
                        seed=seed,
                        C=C_val
                    )
                    filename = (
                        f"instance_{instance_count}"
                        f"_{num_vessels}v{num_berths}b"
                        f"_C{str(C_val).replace('.', '')}.txt"
                    )
                    filepath = os.path.join(args.output, filename)
                    with open(filepath, 'w') as f:
                        f.write(instance_text)
                    print(f"Generated: {filename}")

        print(f"\nTotal validation instances generated: {instance_count}")
        print(f"Saved to: {args.output}")
        return

    # Define sizes for small instances dataset
    # 30 instances: 6 sizes × 5 instances each
    sizes_small = [
        (10, 5),   (10, 5),   
        (20, 10),  (20, 10),  
        (30, 15),  (30, 15),  
        (40, 15),  (40, 15),   
        (50, 20),  (50, 20),  
    ]
    
    print("="*80)
    print("Generating BAP Instances with Exponential Arrivals")
    print("="*80)
    print(f"Output directory: {args.output}")
    print(f"Constant C: {args.C}")
    print(f"Base seed: {args.seed}")
    print(f"Total configurations: {len(set(sizes_small))}")
    print(f"Total instances: {len(sizes_small)}")
    print("="*80)
    print()
    
    generate_dataset(
        output_dir=args.output,
        sizes=sizes_small,
        num_instances_per_size=1,
        C=args.C,
        seed_base=args.seed
    )


if __name__ == '__main__':
    main()
