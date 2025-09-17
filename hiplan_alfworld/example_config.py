"""
Example configuration for HiPlan ALFWorld
Copy and modify this file for your specific setup
"""

import os

# API Configuration
API_CONFIG = {
    # OpenAI API key (set as environment variable for security)
    "api_key": os.getenv("OPENAI_API_KEY", "your-api-key-here"),
    
    # Model to use
    "model": "gpt-4",
    
    # API endpoint (use OpenAI by default)
    "base_url": "https://api.openai.com/v1",
    
    # Generation parameters
    "temperature": 0.0,
    "max_tokens": 2048,
}

# Data Paths
DATA_CONFIG = {
    # ALFWorld data directory (set this to your ALFWorld installation)
    "alfworld_data": os.getenv("ALFWORLD_DATA", "/path/to/alfworld_data"),
    
    # HiPlan data directories
    "processed_data": "./data/processed_data",
    "milestone_data": "./data/milestone_list", 
    "embeddings": "./data/embeddings",
}

# Retrieval Configuration
RETRIEVAL_CONFIG = {
    # Number of demonstrations to retrieve for task-level similarity
    "demo_K": 2,
    
    # Number of trajectory segments to retrieve for milestone similarity
    "trajectory_K": 2,
    
    # Embedding model for retrieval
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
}

# Method Configuration
METHOD_CONFIG = {
    # Enable milestone-based planning
    "with_milestone": True,
    
    # Enable step-wise hint generation
    "with_hint": True,
    
    # Maximum steps per episode
    "max_steps": 50,
    
    # Forward/backward step parameters for retrieval
    "forward_step": 1,
    "backward_step": 1,
}

# Evaluation Configuration  
EVAL_CONFIG = {
    # Number of episodes to evaluate
    "num_episodes": 67,
    
    # Random seed for reproducibility
    "random_seed": 42,
    
    # Enable detailed logging
    "verbose": True,
    
    # Log file path
    "log_file": "./hiplan_evaluation.log",
}

# Experiment Tracking
EXPERIMENT_CONFIG = {
    # Experiment name
    "name": "hiplan_alfworld",
    
    # Output directory for results
    "output_dir": "./results",
    
    # Save trajectories
    "save_trajectories": True,
    
    # Save step-by-step logs
    "save_step_logs": True,
}


def get_config():
    """Get complete configuration dictionary"""
    return {
        "api": API_CONFIG,
        "data": DATA_CONFIG,
        "retrieval": RETRIEVAL_CONFIG,
        "method": METHOD_CONFIG,
        "eval": EVAL_CONFIG,
        "experiment": EXPERIMENT_CONFIG,
    }


def validate_config(config):
    """Validate configuration settings"""
    errors = []
    
    # Check API key
    if not config["api"]["api_key"] or config["api"]["api_key"] == "your-api-key-here":
        errors.append("Please set your OpenAI API key in OPENAI_API_KEY environment variable")
    
    # Check ALFWorld data path
    alfworld_data = config["data"]["alfworld_data"]
    if not os.path.exists(alfworld_data):
        errors.append(f"ALFWorld data directory not found: {alfworld_data}")
    
    # Check required data directories
    for key, path in config["data"].items():
        if key != "alfworld_data" and not os.path.exists(path):
            errors.append(f"Data directory not found: {path}")
    
    if errors:
        print("Configuration errors:")
        for error in errors:
            print(f"  - {error}")
        return False
    
    return True


if __name__ == "__main__":
    # Test configuration
    config = get_config()
    if validate_config(config):
        print("Configuration is valid!")
    else:
        print("Please fix configuration errors before running HiPlan.")