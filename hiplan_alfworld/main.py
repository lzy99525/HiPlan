"""
HiPlan ALFWorld Main Script
Implements the hierarchical planning approach for ALFWorld tasks
"""

import argparse
import json
import logging
import re
import sys
import yaml
import os

from tqdm import tqdm

from api.openai_client import API
from alfworld.agents.environment import get_environment
from utils import load_data, init_logging
from data.retrieval import (
    retrieve_demonstration_task_meta,
    retrieve_demonstration_milestone
)
from prompts.prompt import (
    MILESTONE_PROMPT,
    STEP_WISE_HINT_PROMPT,
    ACTION_PROMPT,
)

import traceback


# Initialize logging
init_logging(logfile="./hiplan_alfworld.log", level=logging.DEBUG)

# Set ALFWORLD_DATA environment variable (update this path as needed)
if 'ALFWORLD_DATA' not in os.environ:
    os.environ["ALFWORLD_DATA"] = "/path/to/alfworld_data/"  # Update this path

# Load configuration
with open('config/base_config.yaml') as f:
    config = yaml.safe_load(f)
env_type = config['env']['type']

# Initialize environment
env = get_environment(env_type)(config, train_eval="eval_out_of_distribution")
env = env.init_env(batch_size=1)

# Initialize LLM client (you need to set your OpenAI API key)
client = API()  # Make sure to set OPENAI_API_KEY environment variable


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="HiPlan ALFWorld Evaluation")
    parser.add_argument("--data_dir", type=str, default="./data/processed_data",
                       help="Directory containing processed demonstration data")
    parser.add_argument("--milestone_dir", type=str, default="./data/milestone_list",
                       help="Directory containing milestone data")
    parser.add_argument("--emb_dir", type=str, default="./data/embeddings",
                       help="Directory containing pre-computed embeddings")
    parser.add_argument("--demo_K", type=int, default=2,
                       help="Number of demonstrations to retrieve")
    parser.add_argument("--trajectory_K", type=int, default=2,
                       help="Number of trajectory segments to retrieve for milestones")
    parser.add_argument("--with_milestone", action="store_true",
                       help="Enable milestone-based planning")
    parser.add_argument("--with_hint", action="store_true",
                       help="Enable step-wise hint generation")
    
    return parser.parse_args()


def process_ob(ob, process_init=False):
    """
    Process observation text to remove location prefixes
    
    Args:
        ob: Observation text
        process_init: Whether to process initial observation
        
    Returns:
        Processed observation text
    """
    if ob.startswith('You arrive at loc '):
        ob = ob[ob.find('. ') + 2:]
    elif ob.startswith('You are in the middle ') and process_init:
        ob = "In the middle of the room" + ob[ob.find(', '):]
    return ob


def make_milestone_prompt(ob, top_k_similar_demos, top_k_similar_milestones):
    """
    Create prompt for milestone generation
    
    Args:
        ob: Initial observation
        top_k_similar_demos: Retrieved similar demonstrations
        top_k_similar_milestones: Corresponding milestone data
        
    Returns:
        Formatted milestone generation prompt
    """
    # Extract task from observation
    task = ob.split("Your task is to: ")[1].split(".")[0]
    
    examples = ""
    for idx, demo in enumerate(top_k_similar_demos):
        # Format milestone information
        milestone_str = ""
        milestone_list = top_k_similar_milestones[idx]
        for index, item in enumerate(milestone_list):
            milestone = item["milestone"]
            milestone_str += f"Milestone {index + 1}: {milestone}\n"

        examples += f"example{idx+1}:\n"
        examples += f"Task:\n"
        examples += demo['trajectory']['task']
        examples += "\n"
        examples += f"Milestone action guide:\n"
        examples += milestone_str
        examples += "\n"

    prompt = MILESTONE_PROMPT.format(task=task, examples=examples)
    return prompt


def make_prompt_hint(current_task, current_traj_list, milestone_action_guide, milestone_retrieved_demos):
    """
    Create step-wise hint generation prompt
    
    Args:
        current_task: Current task description
        current_traj_list: Current trajectory steps
        milestone_action_guide: Milestone-based action guide
        milestone_retrieved_demos: Retrieved milestone demonstrations
        
    Returns:
        Formatted hint generation prompt
    """
    prompt = STEP_WISE_HINT_PROMPT
    result = []
    
    for item in current_traj_list:
        result.append(f"> act: {item['act']}")
        result.append(f"> obs: {item['obs']}")
    current_traj = "\n".join(result)

    similar_trajectories = ""
    for index, demo in enumerate(milestone_retrieved_demos):
        traj = demo["full_trajectory"]
        # Handle both 'task' and 'question' fields for compatibility
        task = traj.get("task") or traj.get("question") or "unknown task"
        similar_trajectories += f"Similar trajectory {index + 1}:\n"
        similar_trajectories += f"-Task: {task}\n"
        example_milestone = demo["matched_milestone"]
        similar_trajectories += f"-Milestone: {example_milestone}\n"
        similar_trajectories += f"-Trajectory:\n"

        example_traj_list = demo["trajectory_segment"]
        for traj_dict in example_traj_list:
            similar_trajectories += f"> act: {traj_dict.get('act', 'None')}\n"
            similar_trajectories += f"> obs: {traj_dict.get('obs', 'None')}\n"

    prompt = prompt.format(
        current_task=current_task,
        current_trajectory=current_traj,
        milestone_list=milestone_action_guide,
        similar_trajectories=similar_trajectories
    )
    return prompt


def make_prompt_action(milestone, top_k_similar_demos, current_task, current_traj_list, hint):
    """
    Create action generation prompt
    
    Args:
        milestone: Milestone action guide
        top_k_similar_demos: Retrieved similar demonstrations
        current_task: Current task description
        current_traj_list: Current trajectory steps
        hint: Step-wise hint
        
    Returns:
        Formatted action generation prompt
    """
    prompt = ACTION_PROMPT

    examples = ""
    for index, demo in enumerate(top_k_similar_demos):
        traj = demo["trajectory"]
        task, traj_data = traj["task"], traj["traj"]

        examples += f"Example_{index + 1}:\n"
        init_ob = traj_data[0]['obs']
        examples += f"{init_ob}\n" + f"Your task is to: {task}\n"
        for step in traj_data:
            if "act" in step:
                examples += f"> {step['act']}\n"
                examples += f"{step['obs']}\n"

    result = []
    for item in current_traj_list:
        result.append(f"> {item['act']}")
        result.append(f"{item['obs']}")
    current_traj = "\n".join(result)

    task_trajectories = current_task + "\n" + current_traj + "\n"

    # Handle different combinations of milestone and hint
    if not hint and not milestone:
        # Remove both hint and milestone sections
        prompt = prompt.replace('''You can follow the hint to take the next action:
{hint}''', "")
        prompt = prompt.replace('''You can refer to the following milestone-based action guide proposed for this task to take action:
{milestone}''', "")
        prompt = prompt.format(
            examples=examples,
            task_trajectories=task_trajectories
        )
    elif not hint:
        # Remove hint section only
        prompt = prompt.replace('''You can follow the hint to take the next action:
{hint}''', "")
        prompt = prompt.format(
            milestone=milestone,
            examples=examples,
            task_trajectories=task_trajectories
        )
    elif not milestone:
        # Remove milestone section only
        prompt = prompt.replace('''You can refer to the following milestone-based action guide proposed for this task to take action:
{milestone}''', "")
        prompt = prompt.format(
            examples=examples,
            task_trajectories=task_trajectories,
            hint=hint
        )
    else:
        # Use both milestone and hint
        prompt = prompt.format(
            milestone=milestone,
            examples=examples,
            task_trajectories=task_trajectories,
            hint=hint
        )
    return prompt


def alfworld_run(
        milestone_embeddings,
        ob_embeddings,
        expert_demos,
        milestones,
        init_ob='',
        task_type='put'
):
    """
    Run a single ALFWorld episode using HiPlan
    
    Args:
        milestone_embeddings: Pre-computed milestone embeddings
        ob_embeddings: Pre-computed observation embeddings
        expert_demos: Expert demonstration data
        milestones: Milestone data
        init_ob: Initial observation
        task_type: Task type identifier
        
    Returns:
        Reward (1 for success, 0 for failure)
    """
    logging.info("-----alfworld_run-----")
    logging.info(init_ob)
    logging.info(task_type)

    actions, current_traj_list, observation = [], [], init_ob

    # Retrieve similar demonstrations
    top_k_similar_demos = retrieve_demonstration_task_meta(
        init_ob, ob_embeddings, expert_demos, args
    )

    # Get corresponding milestones
    top_k_similar_milestones = []
    for demo in top_k_similar_demos:
        top_k_similar_milestones.append(milestones[demo['doc_id']])

    # Generate milestone-based action guide if enabled
    if args.with_milestone:
        try:
            milestone_generation_prompt = make_milestone_prompt(init_ob, top_k_similar_demos, top_k_similar_milestones)
            milestone_action_guide = client(milestone_generation_prompt)
            logging.info('-----milestone_generation-----')
            logging.info(milestone_action_guide)
        except Exception as e:
            logging.error(e)
            logging.info("milestone_generation Error...")
            return 0

    step_hint = ""
    # Main action loop (max 50 steps)
    for i in range(50):
        # Generate step-wise hint if both milestone and hint are enabled
        if args.with_milestone and args.with_hint:
            if i == 0:
                # Extract first milestone
                res_first_milestone = re.search(r'Milestone\s+1:\s+(.+)?', milestone_action_guide, flags=re.IGNORECASE)
                if not res_first_milestone:
                    logging.debug("CANNOT LOCATE FIRST MILESTONE: {}".format(milestone_action_guide))
                    return 0
                current_milestone = res_first_milestone.group(1)
            else:
                # Extract current milestone from previous hint
                if not step_hint:
                    logging.debug("CANNOT FIND step-wise hint: {}".format(step_hint))
                    return 0
                current_milestone_match = re.search(r'Milestone\s+(\d+)', step_hint, flags=re.IGNORECASE)
                if current_milestone_match:
                    current_milestone_index = current_milestone_match.group(1)
                    milestone_match = re.search(rf'Milestone\s+{current_milestone_index}: (.+)', milestone_action_guide, flags=re.IGNORECASE)
                    if milestone_match:
                        current_milestone = milestone_match.group(1)
                    else:
                        current_milestone = "continue with current milestone"
                else:
                    current_milestone = "continue with current milestone"
                    
            # Retrieve milestone-specific demonstrations
            milestone_retrieved_demos = retrieve_demonstration_milestone(
                current_milestone, milestones, milestone_embeddings, expert_demos, args
            )
            logging.info("Demos Retrieval:")
            logging.info(milestone_retrieved_demos)
            
            # Generate step-wise hint
            try:
                step_hint_prompt = make_prompt_hint(init_ob, current_traj_list, milestone_action_guide, milestone_retrieved_demos)
                logging.info(f"Step {i} Hint Prompt: {step_hint_prompt}")
                step_hint = client(step_hint_prompt)
                logging.info(f"Step {i} Hint: {step_hint}")
            except Exception as e:
                logging.error(e)
                logging.info("step_hint Error...")
                return 0

            # Generate action with milestone and hint
            prompt = make_prompt_action(
                milestone_action_guide, top_k_similar_demos, init_ob, current_traj_list, step_hint
            )
        elif args.with_milestone:
            # Generate action with milestone only
            prompt = make_prompt_action(
                milestone_action_guide, top_k_similar_demos, init_ob, current_traj_list, ""
            )
        else:
            # Generate action without milestone or hint (direct approach)
            prompt = make_prompt_action(
                "", top_k_similar_demos, init_ob, current_traj_list, ""
            )

        logging.info(f"{i + 1} Prompt: {prompt}")

        # Generate action
        try:
            action = client(prompt).split('\n')[0].strip().replace("> ", "")
            logging.info(f"Step {i + 1} Action: {action}")
        except Exception as e:
            logging.error(e)
            logging.info("Action Production Error...")
            return 0

        # Fix common action format issues
        action = action.replace(" in ", " in/on ").replace(" on ", " in/on ")
        actions.append(action)

        # Execute action in environment
        observation, reward, done, info = env.step([action])
        observation, reward, done = process_ob(observation[0]), info['won'][0], done[0]

        # Log action and observation
        current_traj_list.append({"act": action, "obs": observation})
        logging.info(f'Act {i + 1}: {action}')
        logging.info(f'Obs {i + 1}: {observation}')

        # Check if episode is done
        if done:
            return reward

    return 0


def main():
    """Main function to run HiPlan evaluation"""
    global args
    
    # Task type mapping
    prefixes = {
        'pick_and_place': 'put',
        'look_at_obj': 'examine',
        'pick_clean_then_place': 'clean',
        'pick_heat_then_place': 'heat',
        'pick_cool_then_place': 'cool',
        'pick_two_obj': 'puttwo'
    }
    
    # Initialize counters
    cnts = [0] * 6  # Total count for each task type
    rs = [0] * 6    # Success count for each task type

    # Load data
    expert_demos, milestones, ob_embeddings, milestone_embeddings = load_data(args)
    logging.debug(args)
    
    # Run evaluation (134 episodes)
    for episode in tqdm(range(134)):
        try:
            # Reset environment and get new task
            ob, info = env.reset()
            
            # Process observation
            ob = '\n'.join(ob[0].split('\n\n')[1:])
            name = '/'.join(info['extra.gamefile'][0].split('/')[-3:-1])
            
            # Determine task type and run episode
            for i, (k, v) in enumerate(prefixes.items()):
                if name.startswith(k):
                    # Run HiPlan for this episode
                    r = alfworld_run(
                        milestone_embeddings[i],
                        ob_embeddings[i],
                        expert_demos[i],
                        milestones[i],
                        init_ob=ob,
                        task_type=v
                    )

                    rs[i] += r
                    cnts[i] += 1
                    break
                    
            print(f"Episode {episode + 1}: reward={r}, "
                  f"success_rates={rs}, counts={cnts}, "
                  f"overall_success_rate={sum(rs) / sum(cnts) if sum(cnts) > 0 else 0:.3f}")
            print('------------\n')

        except Exception as e:
            exc_type, exc_value, exc_traceback = sys.exc_info()
            traceback.print_exception(exc_type, exc_value, exc_traceback, limit=None, file=sys.stdout)
            logging.error(e)
            logging.info("Error...")


if __name__ == '__main__':
    args = parse_args()
    main()