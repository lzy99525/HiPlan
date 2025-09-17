"""
Utility functions for HiPlan ALFWorld
Contains data loading and logging utilities
"""

import os
import json
import torch
import numpy as np
from tqdm import tqdm
import logging


def init_logging(logfile=None, level=logging.INFO):
    """
    Initialize logging configuration
    
    Args:
        logfile: Path to log file (optional)
        level: Logging level (default: INFO)
    """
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
    """
    Load pre-processed demonstration data and embeddings
    
    Args:
        args: Arguments containing data paths
        
    Returns:
        tuple: (demonstrations, milestones, ob_embeddings, milestone_embeddings)
    """
    # Initialize data structures for 6 task types
    demonstrations = {i: [] for i in range(6)}
    milestones = {i: [] for i in range(6)}
    milestone_embeddings = {}
    ob_embeddings = {}
    
    # Load trajectory files
    traj_files = os.listdir(args.data_dir)
    print("Loading trajectory files...")

    for filename in tqdm(traj_files):
        if not filename.endswith('.json'):
            continue
            
        task_type = int(filename[0])
        
        # Load trajectory data
        with open(os.path.join(args.data_dir, filename), "r") as f1:
            traj = json.load(f1)
        
        # Load milestone data
        milestone_path = os.path.join(args.milestone_dir, filename)
        if os.path.exists(milestone_path):
            with open(milestone_path, "r") as f2:
                milestone = json.load(f2)
        else:
            milestone = []
            
        demonstrations[task_type].append(traj)
        milestones[task_type].append(milestone)

    print("Loading pre-computed embeddings...")
    
    # Load embeddings for each task type
    for task_type in range(6):
        ms_emb_path = os.path.join(args.emb_dir, f"{task_type}_milestone_embedding.npy")
        ob_emb_path = os.path.join(args.emb_dir, f"{task_type}_obs_embedding.npy")
        
        if os.path.exists(ms_emb_path):
            milestone_embeddings[task_type] = torch.from_numpy(np.load(ms_emb_path))
        else:
            milestone_embeddings[task_type] = torch.empty(0)
            
        if os.path.exists(ob_emb_path):
            ob_embeddings[task_type] = torch.from_numpy(np.load(ob_emb_path))
        else:
            ob_embeddings[task_type] = torch.empty(0)
    
    return demonstrations, milestones, ob_embeddings, milestone_embeddings