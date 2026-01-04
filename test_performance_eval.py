#!/usr/bin/env python3
"""
Test script for Performance Evaluation feature
"""

from greenhouse_control_system import run_performance_evaluation

if __name__ == "__main__":
    # Run comprehensive performance evaluation with 50 test cases
    results = run_performance_evaluation(num_tests=50)
    
    print("\nTest completed successfully!")
    print(f"\nResults stored in: results dictionary")
    print(f"Keys: {list(results.keys())}")
