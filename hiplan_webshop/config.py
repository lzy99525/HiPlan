"""
Configuration settings for the hierarchical planning WebShop agent
"""

import os
from pathlib import Path

# Experiment settings
DEFAULT_NUM_EPISODES = 50
DEFAULT_MAX_STEPS = 40
DEFAULT_DEMO_K = 2  # Number of demonstrations to retrieve
DEFAULT_TRAJECTORY_K = 2  # Number of trajectory segments to retrieve

# WebShop environment settings
WEBSHOP_URL = "http://localhost:3000"  # Default local WebShop URL
WEBSHOP_TIMEOUT = 10  # Request timeout in seconds

# Model settings
DEFAULT_MODEL_NAME = "gpt-3.5-turbo"
DEFAULT_MAX_TOKENS = 150
DEFAULT_TEMPERATURE = 0.0

# File paths
DATA_DIR = Path("data")
EXPERT_TRAJS_DIR = DATA_DIR / "expert_trajs"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
MILESTONE_DIR = DATA_DIR / "milestone_list"
CHECKPOINTS_DIR = Path("checkpoints")
TRAJECTORIES_DIR = Path("trajectories")

# Logging settings
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s [%(levelname)s] (%(name)s):  %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# WebShop action templates
ACTION_TO_TEMPLATE = {
    'Description': 'description_page.html',
    'Features': 'features_page.html', 
    'Reviews': 'review_page.html',
    'Attributes': 'attributes_page.html',
}

# Standard milestone phases for WebShop tasks
MILESTONE_PHASES = [
    "Search phase",
    "Browse phase", 
    "Evaluation phase",
    "Configuration phase",
    "Purchase phase"
]

# Environment variable names
OPENAI_API_KEY_ENV = "OPENAI_API_KEY"
WEBSHOP_URL_ENV = "WEBSHOP_URL"

def get_webshop_url():
    """Get WebShop URL from environment or use default"""
    return os.getenv(WEBSHOP_URL_ENV, WEBSHOP_URL)

def get_openai_api_key():
    """Get OpenAI API key from environment"""
    return os.getenv(OPENAI_API_KEY_ENV)

def ensure_directories():
    """Create necessary directories if they don't exist"""
    directories = [
        DATA_DIR,
        EXPERT_TRAJS_DIR,
        EMBEDDINGS_DIR,
        MILESTONE_DIR,
        CHECKPOINTS_DIR,
        TRAJECTORIES_DIR
    ]
    
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)