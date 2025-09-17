"""
Build embeddings for demonstrations and milestones
This script creates pre-computed embeddings for efficient retrieval
"""

import os
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import argparse


def build_observation_embeddings(data_dir, output_dir):
    """
    Build embeddings for initial observations
    
    Args:
        data_dir: Directory containing processed demonstration data
        output_dir: Directory to save embeddings
    """
    print("Loading sentence transformer model...")
    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    
    # Process each task type
    for task_type in range(6):
        print(f"Processing task type {task_type}...")
        
        observations = []
        traj_files = [f for f in os.listdir(data_dir) if f.startswith(f"{task_type}_")]
        
        for filename in tqdm(traj_files, desc=f"Loading task {task_type} observations"):
            filepath = os.path.join(data_dir, filename)
            with open(filepath, 'r') as f:
                traj_data = json.load(f)
            
            # Extract initial observation (task description)
            if 'traj' in traj_data and len(traj_data['traj']) > 0:
                init_obs = traj_data['traj'][0]['obs']
                task = traj_data.get('task', '')
                # Combine task and initial observation
                full_obs = f"Your task is to: {task}. {init_obs}"
                observations.append(full_obs)
        
        if observations:
            print(f"Encoding {len(observations)} observations for task type {task_type}...")
            embeddings = model.encode(observations, convert_to_tensor=False, normalize_embeddings=True)
            
            # Save embeddings
            output_path = os.path.join(output_dir, f"{task_type}_obs_embedding.npy")
            np.save(output_path, embeddings)
            print(f"Saved observation embeddings to {output_path}")
        else:
            print(f"No observations found for task type {task_type}")


def build_milestone_embeddings(milestone_dir, output_dir):
    """
    Build embeddings for milestone descriptions
    
    Args:
        milestone_dir: Directory containing milestone data
        output_dir: Directory to save embeddings
    """
    print("Loading sentence transformer model...")
    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    
    # Process each task type
    for task_type in range(6):
        print(f"Processing milestone embeddings for task type {task_type}...")
        
        milestone_texts = []
        milestone_files = [f for f in os.listdir(milestone_dir) if f.startswith(f"{task_type}_")]
        
        for filename in tqdm(milestone_files, desc=f"Loading task {task_type} milestones"):
            filepath = os.path.join(milestone_dir, filename)
            try:
                with open(filepath, 'r') as f:
                    milestone_data = json.load(f)
                
                # Extract milestone descriptions
                for milestone_info in milestone_data:
                    if 'milestone' in milestone_info:
                        milestone_texts.append(milestone_info['milestone'])
            except (json.JSONDecodeError, FileNotFoundError):
                continue
        
        if milestone_texts:
            print(f"Encoding {len(milestone_texts)} milestones for task type {task_type}...")
            embeddings = model.encode(milestone_texts, convert_to_tensor=False, normalize_embeddings=True)
            
            # Save embeddings
            output_path = os.path.join(output_dir, f"{task_type}_milestone_embedding.npy")
            np.save(output_path, embeddings)
            print(f"Saved milestone embeddings to {output_path}")
        else:
            print(f"No milestones found for task type {task_type}")


def main():
    parser = argparse.ArgumentParser(description="Build embeddings for HiPlan")
    parser.add_argument("--data_dir", type=str, default="./processed_data",
                       help="Directory containing processed demonstration data")
    parser.add_argument("--milestone_dir", type=str, default="./milestone_list",
                       help="Directory containing milestone data")
    parser.add_argument("--output_dir", type=str, default="./embeddings",
                       help="Directory to save embeddings")
    parser.add_argument("--build_obs", action="store_true",
                       help="Build observation embeddings")
    parser.add_argument("--build_milestones", action="store_true",
                       help="Build milestone embeddings")
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Build embeddings
    if args.build_obs or (not args.build_obs and not args.build_milestones):
        build_observation_embeddings(args.data_dir, args.output_dir)
    
    if args.build_milestones or (not args.build_obs and not args.build_milestones):
        build_milestone_embeddings(args.milestone_dir, args.output_dir)
    
    print("Embedding building complete!")


if __name__ == "__main__":
    main()