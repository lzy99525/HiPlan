"""
Retrieval system for HiPlan ALFWorld
Implements demonstration retrieval based on task similarity and milestone matching
"""

import torch
import numpy as np
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from sentence_transformers import SentenceTransformer


# Load the embedding model (you may need to download this model separately)
# For open source version, users should download sentence-transformers/all-MiniLM-L6-v2
try:
    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
except:
    print("Warning: Could not load sentence transformer model. Please install sentence-transformers and download the model.")
    model = None


@torch.no_grad()
def retrieve_demonstration_task_meta(init_obs, target_emb, expert_demos, args):
    """
    Retrieve similar demonstrations based on initial observation similarity
    
    Args:
        init_obs: Initial observation text
        target_emb: Pre-computed embeddings for expert demonstrations
        expert_demos: List of expert demonstration trajectories
        args: Arguments containing demo_K (number of demonstrations to retrieve)
        
    Returns:
        List of retrieved demonstrations with similarity scores
    """
    if model is None:
        # Fallback to first K demonstrations if model not available
        retrieved_demos = []
        for idx in range(min(args.demo_K, len(expert_demos))):
            retrieved_demos.append({
                "doc_id": idx,
                "trajectory": expert_demos[idx],
                "step_idx": len(expert_demos[idx]["traj"]) - 1,
                "similarity": 1.0
            })
        return retrieved_demos
    
    # Encode the query observation
    query_emb = model.encode([init_obs], convert_to_tensor=True, normalize_embeddings=True)
    
    # Compute similarity with all target embeddings
    similarity = torch.matmul(query_emb, target_emb.T).view(-1).cpu().numpy()
    order = np.argsort(-similarity)  # Sort by descending similarity

    retrieved_demos = []
    len_trajs = []
    
    # Retrieve top-K most similar demonstrations
    for idx in order[:args.demo_K]:
        step_idx = len(expert_demos[idx]["traj"]) - 1
        retrieved_demos.append({
            "doc_id": idx,
            "trajectory": expert_demos[idx],
            "step_idx": step_idx,
            "similarity": float(similarity[idx])
        })
        len_trajs.append(step_idx)

    # Re-rank by trajectory length (shorter first)
    order = np.argsort(len_trajs)
    retrieved_demos = [retrieved_demos[i] for i in order]

    return retrieved_demos


@torch.no_grad()
def retrieve_demonstration_milestone(milestone, milestone_list, target_emb, expert_demos, args):
    """
    Retrieve demonstrations based on milestone similarity
    
    Args:
        milestone: Current milestone text to match
        milestone_list: List of milestone data for each expert demonstration
        target_emb: Pre-computed milestone embeddings
        expert_demos: List of expert demonstration trajectories  
        args: Arguments containing trajectory_K (number of trajectories to retrieve)
        
    Returns:
        List of retrieved demonstration segments matching the milestone
    """
    if model is None:
        # Fallback behavior if model not available
        return []
    
    # Encode the query milestone
    query_emb = model.encode([milestone], convert_to_tensor=True, normalize_embeddings=True)

    # Compute similarity with all milestone embeddings
    similarity = torch.matmul(query_emb, target_emb.T).view(-1).cpu().numpy()
    order = np.argsort(-similarity)  # Sort by descending similarity

    # Create mapping from flattened index to (trajectory_index, milestone_index)
    raw_traj_idx = []
    raw_mile_idx_in_traj = []
    
    for i, traj_milestones in enumerate(milestone_list):
        for j, _ in enumerate(traj_milestones):
            raw_traj_idx.append(i)
            raw_mile_idx_in_traj.append(j)

    raw_traj_idx = np.array(raw_traj_idx)
    raw_mile_idx_in_traj = np.array(raw_mile_idx_in_traj)

    # Collect unique trajectories (one per trajectory)
    traj_collection = set()
    retrieved_demos = []
    start_step_indices = []

    for idx in order:
        if len(retrieved_demos) >= args.trajectory_K:
            break
            
        # Map back to trajectory and milestone indices
        traj_idx = raw_traj_idx[idx]
        mile_idx = raw_mile_idx_in_traj[idx]

        # Skip if we already selected this trajectory
        if traj_idx in traj_collection:
            continue

        traj_collection.add(traj_idx)

        # Get matched milestone information and corresponding action sequence
        matched_milestone_info = milestone_list[traj_idx][mile_idx]
        action_indices = matched_milestone_info["actions"].copy()
        
        # Add next action if available
        if action_indices[-1] + 1 < len(expert_demos[traj_idx]["traj"]):
            action_indices.append(action_indices[-1] + 1)

        # Extract trajectory segment based on action indices
        trajectory_segment = [expert_demos[traj_idx]["traj"][i] for i in action_indices]

        # Store retrieved demonstration
        retrieved_demos.append({
            "doc_id": traj_idx,
            "matched_milestone": matched_milestone_info["milestone"],  
            "similarity": float(similarity[idx]),
            "trajectory_segment": trajectory_segment,
            "full_trajectory": expert_demos[traj_idx],
        })

        # Record start step for re-ranking
        start_step_indices.append(action_indices[0] if action_indices else float('inf'))

    # Re-rank by start step position in original trajectory
    if retrieved_demos:
        re_rank_order = np.argsort(start_step_indices)
        retrieved_demos = [retrieved_demos[i] for i in re_rank_order]

    return retrieved_demos