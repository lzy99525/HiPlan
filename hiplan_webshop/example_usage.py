"""
Example usage script for the hierarchical planning WebShop agent
"""

import argparse
from pathlib import Path
from config import ensure_directories
from main import main as run_experiment

def create_sample_data():
    """Create sample data structure for demonstration"""
    ensure_directories()
    
    # Create sample expert trajectory
    sample_trajectory = {
        "task": "find a wireless bluetooth headphone under $50",
        "traj": [
            {"act": "search[bluetooth headphone wireless under 50]", "obs": "search results page with multiple headphone options"},
            {"act": "click[B08XYZ123]", "obs": "product page for wireless headphones showing details and options"},
            {"act": "click[Description]", "obs": "product description showing wireless bluetooth capability"},
            {"act": "click[< Prev]", "obs": "return to main product page"},
            {"act": "click[black]", "obs": "selected black color option"},
            {"act": "click[Buy Now]", "obs": "Your score (min 0.0, max 1.0): 1.0"}
        ]
    }
    
    # Save sample trajectory
    traj_dir = Path("data/expert_trajs")
    traj_dir.mkdir(parents=True, exist_ok=True)
    
    import json
    with open(traj_dir / "sample_traj.json", 'w') as f:
        json.dump(sample_trajectory, f, indent=2)
    
    print("Sample trajectory created at data/expert_trajs/sample_traj.json")
    print("Run 'python data/prepare_data.py' to generate embeddings and milestones")

def run_basic_experiment():
    """Run a basic experiment with minimal episodes"""
    import sys
    
    # Set command line arguments
    sys.argv = [
        'example_usage.py',
        '--data_dir', './data/expert_trajs', 
        '--with_milestone',
        '--with_hint',
        '--num_episodes', '5',
        '--max_steps', '20'
    ]
    
    print("Running basic experiment with:")
    print("- 5 episodes")
    print("- 20 max steps per episode") 
    print("- Milestone guidance enabled")
    print("- Step-wise hints enabled")
    
    try:
        run_experiment()
    except Exception as e:
        print(f"Experiment failed: {e}")
        print("Make sure you have:")
        print("1. Set OPENAI_API_KEY environment variable")
        print("2. WebShop server running at http://localhost:3000")
        print("3. Prepared data using data/prepare_data.py")

def run_milestone_only_experiment():
    """Run experiment with only milestone guidance"""
    import sys
    
    sys.argv = [
        'example_usage.py',
        '--data_dir', './data/expert_trajs',
        '--with_milestone', 
        '--num_episodes', '5',
        '--max_steps', '20'
    ]
    
    print("Running milestone-only experiment...")
    try:
        run_experiment()
    except Exception as e:
        print(f"Experiment failed: {e}")

def run_baseline_experiment():
    """Run baseline experiment without milestone or hints"""
    import sys
    
    sys.argv = [
        'example_usage.py',
        '--data_dir', './data/expert_trajs',
        '--num_episodes', '5', 
        '--max_steps', '20'
    ]
    
    print("Running baseline experiment (no milestone, no hints)...")
    try:
        run_experiment()
    except Exception as e:
        print(f"Experiment failed: {e}")

def main():
    parser = argparse.ArgumentParser(description="Example usage of hierarchical planning WebShop agent")
    parser.add_argument("--mode", choices=['create_data', 'basic', 'milestone_only', 'baseline'], 
                       default='basic', help="Experiment mode to run")
    
    args = parser.parse_args()
    
    if args.mode == 'create_data':
        create_sample_data()
    elif args.mode == 'basic':
        run_basic_experiment()
    elif args.mode == 'milestone_only':
        run_milestone_only_experiment()
    elif args.mode == 'baseline':
        run_baseline_experiment()

if __name__ == "__main__":
    main()