import os
import json
import torch
import numpy as np
from tqdm import tqdm
import logging

def init_logging(logfile=None, level=logging.INFO):
    """Initialize logging system"""
    handlers = [
        logging.StreamHandler(),
    ]
    if logfile:
        handlers.append(logging.FileHandler(logfile, mode="a", encoding="utf-8"))

    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] (%(name)s):  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=level,
        handlers=handlers,
    )

def load_data(args):
    """Load preprocessed data - load extracted milestones from milestone_list folder"""
    demonstrations = []
    milestones = []
    
    # Load trajectory files
    traj_files = os.listdir(args.data_dir)
    print(f"Loading trajectory files from {args.data_dir}...")
    
    milestone_dir = os.path.join("data", "milestone_list")
    if not os.path.exists(milestone_dir):
        print(f"Warning: Milestone directory '{milestone_dir}' not found")
    
    for filename in tqdm(traj_files):
        filepath = os.path.join(args.data_dir, filename)
        try:
            # Explicitly specify utf-8 encoding instead of default gbk
            with open(filepath, "r", encoding="utf-8") as f:
                traj = json.load(f)
                
            # Load corresponding milestone file
            milestone_filename = filename.replace(".json", "") + ".json"
            milestone_filepath = os.path.join(milestone_dir, milestone_filename)
            
            if os.path.exists(milestone_filepath):
                # Also use utf-8 encoding
                with open(milestone_filepath, "r", encoding="utf-8") as f:
                    milestone = json.load(f)
            else:
                # If corresponding milestone file not found, use standard milestone
                print(f"Warning: Milestone file not found for {filename}, using standard milestone")
                milestone = get_standard_milestones()
                
            demonstrations.append(traj)
            milestones.append(milestone)
        except Exception as e:
            print(f"Error loading file {filename}: {e}")
    
    print(f"Loaded {len(demonstrations)} trajectory files")
    print(f"Loaded {len(milestones)} milestone files")
    
    print("Loading pre-computed observation embeddings...")
    # Load observation embeddings (only need this, no longer need milestone embeddings)
    ob_emb_path = os.path.join(args.emb_dir, "webshop_obs_embedding.npy")
    
    if os.path.exists(ob_emb_path):
        ob_embeddings = torch.from_numpy(np.load(ob_emb_path))
        print(f"Loaded observation embeddings: {ob_embeddings.shape}")
    else:
        print(f"Warning: Observation embedding file not found at {ob_emb_path}")
        print("Creating dummy embeddings...")
        # Create dummy embeddings if file doesn't exist
        ob_embeddings = torch.randn(len(demonstrations), 384)  # 384 is typical sentence-transformer dimension
    
    return demonstrations, milestones, ob_embeddings, None

def get_standard_milestones():
    """
    Get standard milestone structure for WebShop tasks
    
    Returns:
        List of milestone dictionaries
    """
    return [
        {"milestone": "Search phase", "description": "Formulating and executing search query"},
        {"milestone": "Browse phase", "description": "Examining search results and selecting items"},
        {"milestone": "Evaluation phase", "description": "Assessing product details"},
        {"milestone": "Configuration phase", "description": "Selecting product options"},
        {"milestone": "Purchase phase", "description": "Completing the transaction"}
    ]

def clean_trajectory_data(trajectories):
    """
    Clean and validate trajectory data
    
    Args:
        trajectories: List of trajectory dictionaries
        
    Returns:
        Cleaned trajectory list
    """
    cleaned = []
    
    for traj in trajectories:
        # Ensure required fields exist
        if 'traj' not in traj:
            continue
            
        # Clean individual steps
        cleaned_steps = []
        for step in traj['traj']:
            if 'act' in step and 'obs' in step:
                cleaned_steps.append({
                    'act': str(step['act']).strip(),
                    'obs': str(step['obs']).strip()
                })
        
        if cleaned_steps:
            cleaned_traj = {
                'task': traj.get('task', traj.get('question', 'Unknown task')),
                'traj': cleaned_steps
            }
            cleaned.append(cleaned_traj)
    
    return cleaned

def save_embeddings(embeddings, filepath):
    """
    Save embeddings to file
    
    Args:
        embeddings: Torch tensor or numpy array
        filepath: Output file path
    """
    if isinstance(embeddings, torch.Tensor):
        embeddings = embeddings.cpu().numpy()
    
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    np.save(filepath, embeddings)
    print(f"Embeddings saved to {filepath}")

def load_embeddings(filepath):
    """
    Load embeddings from file
    
    Args:
        filepath: Input file path
        
    Returns:
        Torch tensor of embeddings
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Embedding file not found: {filepath}")
    
    embeddings = np.load(filepath)
    return torch.from_numpy(embeddings)