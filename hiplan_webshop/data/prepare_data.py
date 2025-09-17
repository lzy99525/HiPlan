"""
Data preparation script for WebShop expert trajectories and embeddings
"""

import os
import json
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

def extract_task_instructions(trajectory_dir):
    """
    Extract task instructions from trajectory files for embedding computation
    
    Args:
        trajectory_dir: Directory containing trajectory JSON files
        
    Returns:
        List of task instructions
    """
    instructions = []
    trajectory_files = [f for f in os.listdir(trajectory_dir) if f.endswith('.json')]
    
    for filename in tqdm(trajectory_files, desc="Extracting instructions"):
        filepath = os.path.join(trajectory_dir, filename)
        
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                traj = json.load(f)
            
            # Extract task instruction
            task = traj.get('task', traj.get('question', ''))
            if task:
                instructions.append(task)
            else:
                print(f"Warning: No task found in {filename}")
                
        except Exception as e:
            print(f"Error processing {filename}: {e}")
    
    return instructions

def compute_observation_embeddings(instructions, model_name="sentence-transformers/all-MiniLM-L6-v2"):
    """
    Compute embeddings for task instructions
    
    Args:
        instructions: List of task instruction strings
        model_name: Name of sentence transformer model
        
    Returns:
        Numpy array of embeddings
    """
    print(f"Loading model: {model_name}")
    model = SentenceTransformer(model_name)
    
    print("Computing embeddings...")
    embeddings = model.encode(instructions, 
                             convert_to_tensor=True, 
                             normalize_embeddings=True,
                             show_progress_bar=True)
    
    return embeddings.cpu().numpy()

def create_standard_milestones():
    """
    Create standard milestone structure for WebShop tasks
    
    Returns:
        List of milestone dictionaries
    """
    return [
        {
            "milestone": "Search phase",
            "description": "Formulating and executing search query based on task requirements",
            "actions": ["search[query]"]
        },
        {
            "milestone": "Browse phase", 
            "description": "Examining search results and selecting appropriate items",
            "actions": ["click[product_id]"]
        },
        {
            "milestone": "Evaluation phase",
            "description": "Assessing product details to verify requirements",
            "actions": ["click[Description]", "click[Features]", "click[Reviews]", "click[Attributes]"]
        },
        {
            "milestone": "Configuration phase",
            "description": "Selecting appropriate product options (size, color, etc.)",
            "actions": ["click[option]"]
        },
        {
            "milestone": "Purchase phase",
            "description": "Completing the transaction",
            "actions": ["click[Buy Now]"]
        }
    ]

def generate_milestone_files(trajectory_dir, milestone_dir):
    """
    Generate milestone files for each trajectory
    
    Args:
        trajectory_dir: Directory containing trajectory files
        milestone_dir: Output directory for milestone files
    """
    os.makedirs(milestone_dir, exist_ok=True)
    standard_milestones = create_standard_milestones()
    
    trajectory_files = [f for f in os.listdir(trajectory_dir) if f.endswith('.json')]
    
    for filename in tqdm(trajectory_files, desc="Generating milestones"):
        milestone_filename = filename  # Same name as trajectory file
        milestone_filepath = os.path.join(milestone_dir, milestone_filename)
        
        # For now, use standard milestones for all trajectories
        # In practice, you might want to customize based on trajectory content
        with open(milestone_filepath, 'w', encoding='utf-8') as f:
            json.dump(standard_milestones, f, indent=2, ensure_ascii=False)

def main():
    """Main data preparation function"""
    # Configuration
    data_dir = Path("expert_trajs")  # Directory with expert trajectories
    embedding_dir = Path("embeddings")  # Output directory for embeddings
    milestone_dir = Path("milestone_list")  # Output directory for milestones
    
    # Create output directories
    embedding_dir.mkdir(exist_ok=True)
    milestone_dir.mkdir(exist_ok=True)
    
    if not data_dir.exists():
        print(f"Error: Trajectory directory {data_dir} not found")
        print("Please create the directory and add your expert trajectory JSON files")
        return
    
    # Extract task instructions
    print("Step 1: Extracting task instructions...")
    instructions = extract_task_instructions(data_dir)
    print(f"Extracted {len(instructions)} task instructions")
    
    if not instructions:
        print("No instructions found. Please check your trajectory files.")
        return
    
    # Compute embeddings
    print("Step 2: Computing observation embeddings...")
    embeddings = compute_observation_embeddings(instructions)
    
    # Save embeddings
    embedding_file = embedding_dir / "webshop_obs_embedding.npy"
    np.save(embedding_file, embeddings)
    print(f"Embeddings saved to {embedding_file}")
    print(f"Embedding shape: {embeddings.shape}")
    
    # Generate milestone files
    print("Step 3: Generating milestone files...")
    generate_milestone_files(data_dir, milestone_dir)
    print(f"Milestone files saved to {milestone_dir}")
    
    print("Data preparation completed!")

if __name__ == "__main__":
    main()