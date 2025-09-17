import torch
import numpy as np
import os
from sentence_transformers import SentenceTransformer

# Pre-load the embedding model
# Note: In practice, you should download and cache the model locally
model_path = "sentence-transformers/all-MiniLM-L6-v2"  # Default model path
try:
    # Try to load from local cache if available
    local_model_path = os.path.join(os.path.dirname(__file__), "..", "models", "sentence-transformer")
    if os.path.exists(local_model_path):
        model = SentenceTransformer(local_model_path)
    else:
        model = SentenceTransformer(model_path)
except Exception as e:
    print(f"Warning: Could not load sentence transformer model: {e}")
    model = None

# Trajectory-level retrieval with initial instruction (adapted for WebShop)
@torch.no_grad()
def retrieve_demonstration_task_meta(instruction, target_emb, expert_demos, args):
    """
    Retrieve similar webshop task demonstrations based on initial instruction
    
    Args:
        instruction: Initial task instruction
        target_emb: Target embeddings for similarity comparison
        expert_demos: Expert demonstration trajectories
        args: Arguments containing demo_K for number of demonstrations
        
    Returns:
        List of retrieved demonstration dictionaries
    """
    
    # Extract task description from instruction
    task_desc = instruction
    if "WebShop \nInstruction:  \n" in instruction:
        task_desc = instruction.replace("WebShop \nInstruction:  \n", "").replace(" \n[Search] ", "").strip()
    
    if model is None:
        # Fallback: return first few demonstrations
        retrieved_demos = []
        for idx in range(min(args.demo_K, len(expert_demos))):
            step_idx = len(expert_demos[idx]["traj"]) - 1
            retrieved_demos.append({
                "doc_id": idx,
                "trajectory": expert_demos[idx],
                "step_idx": step_idx,
                "similarity": 1.0
            })
        return retrieved_demos
    
    # Encode query vector
    query_emb = model.encode([task_desc], convert_to_tensor=True, normalize_embeddings=True)
    
    # Calculate similarity
    similarity = torch.matmul(query_emb, target_emb.T).view(-1).cpu().numpy()
    order = np.argsort(-similarity)

    retrieved_demos, len_trajs = [], []
    for idx in order[:args.demo_K]:
        if idx < len(expert_demos):
            step_idx = len(expert_demos[idx]["traj"]) - 1
            retrieved_demos.append({
                "doc_id": idx,
                "trajectory": expert_demos[idx],
                "step_idx": step_idx,
                "similarity": similarity[idx]
            })
            len_trajs.append(step_idx)

    # Re-rank by length
    if len_trajs:
        order = np.argsort(len_trajs)
        retrieved_demos = [retrieved_demos[i] for i in order]

    # If no retrieval results, return dummy result
    if not retrieved_demos:
        retrieved_demos = [{
            "doc_id": 0,
            "trajectory": {"task": "dummy shopping task", "traj": []},
            "similarity": 0.0
        }]

    return retrieved_demos

# Simplified Step-level retrieval, no longer depends on milestone embeddings
def retrieve_demonstration_milestone(milestone_text, milestones, _, expert_demos, args):
    """
    Retrieve relevant trajectory segments based on milestone text directly,
    no longer using milestone embeddings
    
    Args:
        milestone_text: Current milestone text
        milestones: List of milestones
        _: No longer used milestone embeddings (kept for interface compatibility)
        expert_demos: Expert trajectories
        args: Arguments containing trajectory_K
    
    Returns:
        List of retrieved trajectory segments
    """
    # Standard milestone categories
    milestone_categories = [
        "Search phase", 
        "Browse phase", 
        "Evaluation phase", 
        "Configuration phase", 
        "Purchase phase"
    ]
    
    # Determine which category current milestone belongs to
    current_category = None
    for category in milestone_categories:
        if category in milestone_text:
            current_category = category
            break
    
    if not current_category:
        current_category = milestone_categories[0]  # Default to search phase
    
    # Determine milestone index
    milestone_index = milestone_categories.index(current_category)
    
    # Retrieve trajectories with similar tasks
    retrieved_demos = []
    
    # Extract actions from corresponding milestone phase from each trajectory
    for demo_idx, (demo, demo_milestones) in enumerate(zip(expert_demos, milestones)):
        if demo_idx >= args.trajectory_K:
            break
            
        # Find corresponding milestone in this demonstration
        target_milestone = None
        if milestone_index < len(demo_milestones):
            target_milestone = demo_milestones[milestone_index]
        else:
            # If no corresponding milestone, use the last one
            target_milestone = demo_milestones[-1] if demo_milestones else None
        
        if target_milestone is None:
            continue
        
        # Extract trajectory segment for this milestone
        traj = demo.get("traj", [])
        if not traj:
            continue
            
        # Simple heuristic: assign trajectory segments to milestones based on position
        segment_size = max(1, len(traj) // len(milestone_categories))
        start_idx = milestone_index * segment_size
        end_idx = min((milestone_index + 1) * segment_size, len(traj))
        
        trajectory_segment = traj[start_idx:end_idx]
        
        if trajectory_segment:
            retrieved_demos.append({
                "doc_id": demo_idx,
                "matched_milestone": target_milestone.get("milestone", current_category),
                "similarity": 1.0,  # Default similarity
                "trajectory_segment": trajectory_segment,
                "full_trajectory": demo,
            })
    
    # If no results found, create a dummy result
    if not retrieved_demos:
        retrieved_demos = [{
            "doc_id": 0,
            "matched_milestone": current_category,
            "similarity": 0.0,
            "trajectory_segment": [{"act": "search[product]", "obs": "search results"}],
            "full_trajectory": {"task": "dummy task", "traj": []},
        }]
    
    return retrieved_demos

def compute_text_embeddings(texts, model_path=None):
    """
    Compute embeddings for a list of texts
    
    Args:
        texts: List of text strings
        model_path: Optional path to sentence transformer model
        
    Returns:
        Torch tensor of embeddings
    """
    global model
    
    if model is None and model_path:
        try:
            model = SentenceTransformer(model_path)
        except Exception as e:
            print(f"Warning: Could not load model from {model_path}: {e}")
            return torch.randn(len(texts), 384)  # Return dummy embeddings
    
    if model is None:
        print("Warning: No model available, returning dummy embeddings")
        return torch.randn(len(texts), 384)
    
    embeddings = model.encode(texts, convert_to_tensor=True, normalize_embeddings=True)
    return embeddings

def preprocess_demonstrations(demonstrations):
    """
    Preprocess demonstration data for retrieval
    
    Args:
        demonstrations: List of demonstration dictionaries
        
    Returns:
        Processed demonstrations
    """
    processed = []
    
    for demo in demonstrations:
        if 'traj' not in demo:
            continue
            
        # Ensure each step has required fields
        cleaned_traj = []
        for step in demo['traj']:
            if 'act' in step and 'obs' in step:
                cleaned_traj.append({
                    'act': str(step['act']).strip(),
                    'obs': str(step['obs']).strip()
                })
        
        if cleaned_traj:
            processed_demo = {
                'task': demo.get('task', demo.get('question', 'Unknown task')),
                'traj': cleaned_traj
            }
            processed.append(processed_demo)
    
    return processed