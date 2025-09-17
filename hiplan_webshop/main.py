import argparse
import json
import logging
import re
import sys
import os
import pickle
import urllib.parse
from datetime import datetime
from pathlib import Path
from tqdm import tqdm

import requests
from bs4 import BeautifulSoup
from bs4.element import Comment

from api.llm_client import OpenAIClient
from utils import load_data, init_logging
from data.retrieval import (
    retrieve_demonstration_task_meta,
    retrieve_demonstration_milestone
)

from prompts.prompt import (
    STEP_WISE_HINT_PROMPT,
    ACTION_PROMPT
)

import traceback

# Initialize logging
init_logging(logfile="./webshop_experiment.log", level=logging.DEBUG)

# WebShop configuration
WEBSHOP_URL = "http://localhost:3000"  # Default local webshop URL
ACTION_TO_TEMPLATE = {
    'Description': 'description_page.html',
    'Features': 'features_page.html',
    'Reviews': 'review_page.html',
    'Attributes': 'attributes_page.html',
}

# Checkpoint directory
CHECKPOINT_DIR = Path("checkpoints")
CHECKPOINT_DIR.mkdir(exist_ok=True)

# Initialize LLM client
client = OpenAIClient()

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./data/expert_trajs")
    parser.add_argument("--emb_dir", type=str, default="./data/embeddings")
    parser.add_argument("--demo_K", type=int, default=2)
    parser.add_argument("--trajectory_K", type=int, default=2)

    parser.add_argument("--with_milestone", action="store_true")
    parser.add_argument("--with_hint", action="store_true")
    parser.add_argument("--num_episodes", type=int, default=200)
    parser.add_argument("--start_episode", type=int, default=0)
    parser.add_argument("--max_steps", type=int, default=40)

    args = parser.parse_args()
    return args

def clean_str(p):
    """Clean string encoding"""
    return p.encode().decode("unicode-escape").encode("latin1").decode("utf-8")

def tag_visible(element):
    """Check if HTML element is visible"""
    if element.parent.name in {'style', 'script', 'head', 'title', 'meta', '[document]'}:
        return False
    if isinstance(element, Comment):
        return False
    return True

def webshop_text(session, page_type, query_string='', page_num=1, asin='', options={}, subpage='', **kwargs):
    """Get text content from WebShop"""
    if page_type == 'init':
        url = f'{WEBSHOP_URL}/{session}'
    elif page_type == 'search':
        url = f'{WEBSHOP_URL}/search_results/{session}/{query_string}/{page_num}'
    elif page_type == 'item':
        options_str = urllib.parse.quote(str(options))
        url = f'{WEBSHOP_URL}/item_page/{session}/{asin}/{query_string}/{page_num}/{options_str}'
    elif page_type == 'item_sub':
        options_str = urllib.parse.quote(str(options))
        url = f'{WEBSHOP_URL}/item_sub_page/{session}/{asin}/{query_string}/{page_num}/{subpage}/{options_str}'
    elif page_type == 'end':
        options_str = urllib.parse.quote(str(options))
        url = f'{WEBSHOP_URL}/done/{session}/{asin}/{options_str}'

    logging.debug(f"Request URL: {url}")
    try:
        response = requests.get(url, timeout=10)
        html = response.text
    except requests.exceptions.RequestException as e:
        return f"Network connection error: {e}", {}
    
    html_obj = BeautifulSoup(html, 'html.parser')
    texts = html_obj.findAll(text=True)
    visible_texts = list(filter(tag_visible, texts))
    
    observation = ''
    option_type = ''
    options = {}
    asins = []
    cnt = 0
    prod_cnt = 0
    just_prod = 0
    
    for t in visible_texts:
        if t == '\n': continue
        if t.replace('\n', '').replace('\\n', '').replace(' ', '') == '': continue
        
        if t.parent.name == 'button':  # button
            processed_t = f'\n[{t}] '
        elif t.parent.name == 'label':  # options
            if f"'{t}'" in url:
                processed_t = f'[[{t}]]'
            else:
                processed_t = f'[{t}]'
            options[str(t)] = option_type
        elif t.parent.get('class') == ["product-link"]:  # product asins
            processed_t = f'\n[{t}] '
            if prod_cnt >= 3:
                processed_t = ''
            prod_cnt += 1
            asins.append(str(t))
            just_prod = 0
        else:  # regular, unclickable text
            processed_t = '\n' + str(t) + ' '
            if cnt < 2 and page_type != 'init': 
                processed_t = ''
            if just_prod <= 2 and prod_cnt >= 4: 
                processed_t = ''
            option_type = str(t)
            cnt += 1
        just_prod += 1
        observation += processed_t
    
    info = {}
    if options:
        info['option_types'] = options
    if asins:
        info['asins'] = asins
    if 'Your score (min 0.0, max 1.0)' in visible_texts:
        idx = visible_texts.index('Your score (min 0.0, max 1.0)')
        if idx + 1 < len(visible_texts):
            try:
                info['reward'] = float(visible_texts[idx + 1])
                observation = 'Your score (min 0.0, max 1.0): ' + (visible_texts[idx + 1])
            except (ValueError, IndexError):
                info['reward'] = 0.0
                observation = 'Your score (min 0.0, max 1.0): 0.0'
        else:
            info['reward'] = 0.0
            observation = 'Your score (min 0.0, max 1.0): 0.0'
    
    return clean_str(observation), info

class WebshopEnv:
    """WebShop environment class"""
    def __init__(self):
        self.sessions = {}
    
    def step(self, session, action):
        """Execute action and return observation"""
        done = False
        observation_ = None
        
        try:
            if action == 'reset':
                self.sessions[session] = {'session': session, 'page_type': 'init'}
            elif action.startswith('search['):
                assert self.sessions[session]['page_type'] == 'init'
                query = action[7:-1]
                self.sessions[session] = {'session': session, 'page_type': 'search',
                                        'query_string': query, 'page_num': 1}
            elif action.startswith('click['):
                button = action[6:-1]
                if button == 'Buy Now':
                    assert self.sessions[session]['page_type'] == 'item'
                    self.sessions[session]['page_type'] = 'end'
                    done = True
                elif button == 'Back to Search':
                    assert self.sessions[session]['page_type'] in ['search', 'item_sub', 'item']
                    self.sessions[session] = {'session': session, 'page_type': 'init'}
                elif button == 'Next >':
                    assert False, "Next button is disabled."
                elif button == '< Prev':
                    assert self.sessions[session]['page_type'] in ['search', 'item_sub', 'item']
                    if self.sessions[session]['page_type'] == 'search':
                        assert False
                        self.sessions[session]['page_num'] -= 1
                    elif self.sessions[session]['page_type'] == 'item_sub':
                        self.sessions[session]['page_type'] = 'item'
                    elif self.sessions[session]['page_type'] == 'item':
                        self.sessions[session]['page_type'] = 'search'
                        self.sessions[session]['options'] = {}
                elif button in ACTION_TO_TEMPLATE:
                    assert self.sessions[session]['page_type'] == 'item'
                    self.sessions[session]['page_type'] = 'item_sub'
                    self.sessions[session]['subpage'] = button
                else:
                    if self.sessions[session]['page_type'] == 'search':
                        assert button in self.sessions[session].get('asins', [])
                        self.sessions[session]['page_type'] = 'item'
                        self.sessions[session]['asin'] = button
                    elif self.sessions[session]['page_type'] == 'item':
                        assert 'option_types' in self.sessions[session]
                        # Case-insensitive check for options
                        button_lower = button.lower()
                        found_option_key = None
                        for key in self.sessions[session]['option_types']:
                            if key.lower() == button_lower:
                                found_option_key = key
                                break
                        assert found_option_key is not None, (button, self.sessions[session]['option_types'])
                        
                        option_type = self.sessions[session]['option_types'][found_option_key]
                        
                        if 'options' not in self.sessions[session]:
                            self.sessions[session]['options'] = {}
                        self.sessions[session]['options'][option_type] = found_option_key
                        observation_ = f'You have clicked {found_option_key}.'
                    else:
                        assert False, f'Cannot click {button} from current page.'
            else:
                assert False, "Invalid action."
            
            observation, info = webshop_text(**self.sessions[session])
            if observation_:
                observation = observation_
            self.sessions[session].update(info)
            reward = info.get('reward', 0.0)
            return observation, reward, done
            
        except AssertionError as e:
            logging.error(f"Invalid action in step: {e}")
            return f'Invalid action!', 0.0, False
        except Exception as e:
            logging.error(f"Error in step: {e}")
            return f'Error: {str(e)}', 0.0, False

def format_milestone_guide(milestone):
    """
    Format milestone data into readable text guide
    
    Args:
        milestone: Milestone data loaded from milestone_list
        
    Returns:
        Formatted milestone text
    """
    milestone_guide = []
    
    for i, item in enumerate(milestone):
        milestone_guide.append(f"Milestone {i+1}: {item['milestone']}")
    
    return "\n".join(milestone_guide)

def make_prompt_hint(instruction, current_traj_list, milestone_action_guide, milestone_retrieved_demos):
    """Create step-wise hint prompt"""
    prompt = STEP_WISE_HINT_PROMPT
    result = []
    
    for item in current_traj_list:
        result.append(f"> act: {item['act']}")
        result.append(f"> obs: {item['obs']}")
    current_traj = "\n".join(result)

    similar_trajectories = ""
    for index, demo in enumerate(milestone_retrieved_demos):
        traj = demo["full_trajectory"]
        # Support both 'task' and 'question' fields
        task = traj.get("task") or traj.get("question") or "unknown task"
        traj_steps = traj["traj"]
        similar_trajectories += f"Similar trajectory {index+1}:\n"
        similar_trajectories += f"-Task: {task}\n"
        example_milestone = demo["matched_milestone"]
        similar_trajectories += f"-Milestone: {example_milestone}\n"
        similar_trajectories += f"-Trajectory:\n"

        example_traj_list = demo["trajectory_segment"]
        for id, traj_dict in enumerate(example_traj_list):
            similar_trajectories += f"> act: {traj_dict.get('act', 'None')}\n"
            similar_trajectories += f"> obs: {traj_dict.get('obs', 'None')}\n"

    prompt = prompt.format(
        current_task=instruction,
        current_trajectory=current_traj,
        similar_trajectories=similar_trajectories

    )
    return prompt

def make_prompt_action(milestone, top_k_similar_demos, instruction, current_traj_list, hint):
    """Create action generation prompt"""
    prompt = ACTION_PROMPT

    examples = ""
    for index, demo in enumerate(top_k_similar_demos):
        traj = demo["trajectory"]
        # Support both "task" and "question" keys
        task = traj.get("task") or traj.get("question", instruction)
        traj_data = traj.get("traj", [])

        examples += f"Example_{index + 1}:\n"
        examples += f"Task: {task}\n"
        for step in traj_data:
            if "act" in step:
                examples += f"Action: {step['act']}\n"
                examples += f"Observation: {step['obs']}\n"

    result = []
    for item in current_traj_list:
        result.append(f"Action: {item['act']}")
        result.append(f"Observation: {item['obs']}")
    current_traj = "\n".join(result)

    task_trajectories = instruction + "\n" + current_traj + "\n"

    if not hint and not milestone:
        replace_str = '''You can follow the hint for the next action:
{hint}'''
        prompt = prompt.replace(replace_str, "")
        replace_str = '''You can refer to the following milestone-based action guide proposed for this task:
{milestone}'''
        prompt = prompt.replace(replace_str, "")
        prompt = prompt.format(
            examples=examples,
            task_trajectories=task_trajectories
        )
    elif not hint:
        replace_str = '''You can follow the hint for the next action:
{hint}'''
        prompt = prompt.replace(replace_str, "")
        prompt = prompt.format(
            milestone=milestone,
            examples=examples,
            task_trajectories=task_trajectories
        )
    elif not milestone:
        replace_str = '''You can refer to the following milestone-based action guide proposed for this task:
{milestone}'''
        prompt = prompt.replace(replace_str, "")
        prompt = prompt.format(
            examples=examples,
            task_trajectories=task_trajectories,
            hint=hint
        )
    else:
        prompt = prompt.format(
            milestone=milestone,
            examples=examples,
            task_trajectories=task_trajectories,
            hint=hint
        )
    return prompt

def save_step_log(step_logs, episode_idx, step_idx, action, observation, thought=None):
    """Save information for each step"""
    step_info = {
        'episode': episode_idx,
        'step': step_idx,
        'action': action,
        'observation': observation,
        'thought': thought,
        'timestamp': datetime.now().isoformat()
    }
    
    step_logs.append(step_info)
    
    # Save each episode's step logs to separate file in real time
    episode_log_file = CHECKPOINT_DIR / f"episode_{episode_idx}_logs.json"
    episode_logs = [log for log in step_logs if log['episode'] == episode_idx]
    with open(episode_log_file, 'w', encoding='utf-8') as f:
        json.dump(episode_logs, f, indent=2, ensure_ascii=False)

def save_checkpoint(experiment_name, episode_idx, results, step_logs):
    """Save checkpoint"""
    checkpoint_data = {
        'experiment_name': experiment_name,
        'episode_idx': episode_idx,
        'results': results,
        'step_logs': step_logs,
        'timestamp': datetime.now().isoformat()
    }
    
    checkpoint_file = CHECKPOINT_DIR / f"{experiment_name}_checkpoint_{episode_idx}.pkl"
    with open(checkpoint_file, 'wb') as f:
        pickle.dump(checkpoint_data, f)
    
    latest_file = CHECKPOINT_DIR / f"{experiment_name}_latest.json"
    with open(latest_file, 'w') as f:
        json.dump({
            'latest_episode': episode_idx,
            'checkpoint_file': str(checkpoint_file),
            'timestamp': checkpoint_data['timestamp'],
            'total_episodes': len(results),
            'success_count': len([r for r in results if r == 1])
        }, f, indent=2)
    
    logging.info(f"Checkpoint saved: {checkpoint_file}")

def load_checkpoint(experiment_name):
    """Load checkpoint"""
    latest_file = CHECKPOINT_DIR / f"{experiment_name}_latest.json"
    
    if not latest_file.exists():
        logging.info("No checkpoint found, starting from scratch")
        return experiment_name, 0, [], []
    
    try:
        with open(latest_file, 'r') as f:
            latest_info = json.load(f)
        
        checkpoint_file = Path(latest_info['checkpoint_file'])
        if not checkpoint_file.exists():
            logging.warning(f"Checkpoint file {checkpoint_file} not found, starting from scratch")
            return experiment_name, 0, [], []
        
        with open(checkpoint_file, 'rb') as f:
            checkpoint_data = pickle.load(f)
        
        logging.info(f"Checkpoint loaded: {checkpoint_file}")
        logging.info(f"Resuming from episode {checkpoint_data['episode_idx'] + 1}")
        
        return (experiment_name, 
                checkpoint_data['episode_idx'] + 1,  # Start from next episode
                checkpoint_data['results'],
                checkpoint_data['step_logs'])
    except Exception as e:
        logging.error(f"Error loading checkpoint: {e}")
        return experiment_name, 0, [], []

def get_current_milestone_phase(i, current_traj_list, milestone, step_hint):
    """
    Determine current milestone phase based on step, trajectory, milestone and hint
    
    Args:
        i: Current step index
        current_traj_list: Current trajectory
        milestone: Milestone data
        step_hint: Hint generated from previous step
        
    Returns:
        Current milestone text
    """
    milestone_phases = [item["milestone"] for item in milestone]
    
    # Default: select milestone phase by step order
    default_phase_idx = min(i // 5, len(milestone_phases) - 1)
    current_milestone = milestone_phases[default_phase_idx]
    
    # Determine milestone based on trajectory state
    action_count = len(current_traj_list)
    if action_count == 0:
        # Just started, in search phase
        return milestone_phases[0]
    elif action_count == 1 and current_traj_list[0]["act"].startswith("search"):
        # Already executed search, in browse phase
        return milestone_phases[1]
    
    # Extract current milestone from hint
    if step_hint:
        milestone_match = re.search(r'Current Milestone:.*?(\w+\s+phase)', step_hint, flags=re.IGNORECASE|re.DOTALL)
        if milestone_match:
            phase_text = milestone_match.group(1).strip().lower()
            for idx, phase in enumerate(milestone_phases):
                if phase.lower() in phase_text:
                    current_milestone = milestone_phases[idx]
                    break
    
    # Determine based on action history
    if any(item["act"].startswith("click[Buy Now]") for item in current_traj_list):
        # Already clicked buy button, in purchase phase
        return milestone_phases[4]
    elif any(item["act"].startswith("click[") and any(option in item["act"] for option in ["[black]", "[red]", "[blue]", "[large]", "[medium]", "[small]"]) for item in current_traj_list):
        # Already selected configuration options, in configuration phase
        return milestone_phases[3]
    elif any(item["act"].startswith("click[") and any(option in item["act"] for option in ["Description", "Features", "Reviews", "Attributes"]) for item in current_traj_list):
        # Viewed product details, in evaluation phase
        return milestone_phases[2]
    
    return current_milestone

def save_trajectory(session_id, current_traj_list, reward):
    """Save complete task trajectory"""
    trajectory_dir = Path("trajectories")
    trajectory_dir.mkdir(exist_ok=True)
    
    trajectory_data = {
        'session_id': session_id,
        'timestamp': datetime.now().isoformat(),
        'reward': reward,
        'success': reward == 1.0,
        'trajectory': current_traj_list
    }
    
    trajectory_file = trajectory_dir / f"trajectory_{session_id}.json"
    with open(trajectory_file, 'w', encoding='utf-8') as f:
        json.dump(trajectory_data, f, indent=2, ensure_ascii=False)
    
    logging.info(f"Trajectory saved: {trajectory_file}")

def webshop_run(
        session_id,
        ob_embeddings,
        expert_demos,
        milestones,
        args,
        step_logs
):
    """Run single webshop episode"""
    logging.info(f"-----webshop_run session {session_id}-----")
    
    env = WebshopEnv()
    actions, current_traj_list = [], []
    
    # Reset environment
    action = 'reset'
    try:
        observation, reward, done = env.step(session_id, action)
    except Exception as e:
        logging.error(f"Error resetting environment: {e}")
        return 0
    
    if not observation.strip():
        logging.error("Initial observation is empty")
        return 0
    
    instruction = observation
    logging.info(f"Initial instruction: {instruction}")
    
    # Retrieve similar examples
    try:
        top_k_similar_demos = retrieve_demonstration_task_meta(
            instruction, ob_embeddings, expert_demos, args
        )

        # Ensure retrieval results contain complete trajectories
        for i, demo in enumerate(top_k_similar_demos):
            if not demo["trajectory"].get("traj"):
                doc_id = demo["doc_id"]
                if 0 <= doc_id < len(expert_demos):
                    top_k_similar_demos[i]["trajectory"]["traj"] = expert_demos[doc_id].get("traj", [])
        print(f"Retrieved demonstrations: {top_k_similar_demos}")
    except Exception as e:
        logging.error(f"Error retrieving demonstrations: {e}")
        logging.warning("Creating backup retrieval results.")
        return 0
    
    # Use milestone
    milestone_action_guide = None
    milestone_data = None
    
    if args.with_milestone:
        # Use first milestone from retrieved similar examples
        if top_k_similar_demos and len(top_k_similar_demos) > 0:
            demo_id = top_k_similar_demos[0].get("doc_id", 0)
            if 0 <= demo_id < len(milestones):
                milestone_data = milestones[demo_id]
        
        # Format milestone as text
        milestone_action_guide = format_milestone_guide(milestone_data)
        logging.info(f'Using milestone: {milestone_action_guide}')

        print(f"Milestone data: {milestone_action_guide}")
    
    step_hint = ""
    for i in range(args.max_steps):
        # Record current environment state
        if session_id in env.sessions:
            logging.info(f"Step {i+1} - Current page_type: {env.sessions[session_id].get('page_type', 'unknown')}")
            if 'options' in env.sessions[session_id]:
                logging.info(f"Step {i+1} - Current options: {env.sessions[session_id]['options']}")
        
        # Process milestone and hint
        if args.with_milestone and args.with_hint:
            # Determine current milestone phase
            current_milestone = get_current_milestone_phase(i, current_traj_list, milestone_data, step_hint)
            print(f"Current milestone: {current_milestone}")
            
            # Milestone retrieval
            try:
                milestone_retrieved_demos = retrieve_demonstration_milestone(
                    current_milestone, milestones, None, expert_demos, args
                )
                
                # Generate step-wise hint
                step_hint_prompt = make_prompt_hint(
                    instruction, current_traj_list, None, milestone_retrieved_demos
                )
                print(f"Step-wise hint prompt {i + 1}: {step_hint_prompt}")
                step_hint = client(step_hint_prompt)
                print(f"Step {i + 1} Hint: {step_hint}")
            except Exception as e:
                logging.error(f"Error generating hint: {e}")
                logging.info(f"Using fallback hint: {step_hint}")
                step_hint = step_hint or "Continue with the task."
            
            # Generate action
            prompt = make_prompt_action(
                milestone_action_guide, top_k_similar_demos, instruction, current_traj_list, step_hint
            )

        elif args.with_milestone:
            prompt = make_prompt_action(
                milestone_action_guide, top_k_similar_demos, instruction, current_traj_list, ""
            )
        else:
            prompt = make_prompt_action(
                "", top_k_similar_demos, instruction, current_traj_list, ""
            )
        
        logging.info(f"Step {i + 1} Prompt: {prompt}")
        print(f"Step {i + 1} Prompt: {prompt}")
        
        try:
            action = client(prompt).split('\n')[0].strip()
            # Clean action format
            action = action.replace("Action: ", "").strip()
            logging.info(f"Step {i + 1} Action: {action}")
            print(f"Step {i + 1} Action: {action}")
        except Exception as e:
            logging.error(f"Error generating action: {e}")
            return 0
        
        # Check if action is Buy Now and record current state
        if action == "click[Buy Now]" or "Buy Now" in action:
            if session_id in env.sessions:
                logging.info(f"Buy Now Action - Current page type: {env.sessions[session_id].get('page_type', 'unknown')}")
                logging.info(f"Buy Now Action - Session state: {env.sessions[session_id]}")
        
        # Execute action
        try:
            observation, reward, done = env.step(session_id, action)
        except Exception as e:
            logging.error(f"Error executing action '{action}': {e}")
            observation = f"Error: {str(e)}"
            reward = 0.0
            done = False
        
        # Debug info - print available options on current page
        if session_id in env.sessions:
            page_type = env.sessions[session_id].get('page_type', '')
            logging.info(f"After action - Current page type: {page_type}")
            
            if 'item' in page_type and 'option_types' in env.sessions[session_id]:
                logging.info(f'Available options: {list(env.sessions[session_id]["option_types"].keys())}')
        
        # Record trajectory
        current_traj_list.append({"act": action, "obs": observation})
        save_step_log(step_logs, session_id, i, action, observation)
        
        logging.info(f'Step {i + 1} - Action: {action}')
        logging.info(f'Step {i + 1} - Observation: {observation}')
        
        if done:
            logging.info(f'Episode finished with reward: {reward}')
            # Save complete trajectory
            save_trajectory(session_id, current_traj_list, reward)
            return reward
    
    # If max steps reached without completion, also save trajectory
    save_trajectory(session_id, current_traj_list, 0)
    return 0

def run_episodes(args, expert_demos, milestones, ob_embeddings):
    """Run multiple episodes"""
    experiment_name = f"webshop_{'milestone_' if args.with_milestone else ''}{'hint_' if args.with_hint else ''}exp"
    
    # Try to load checkpoint
    _, start_episode, results, step_logs = load_checkpoint(experiment_name)
    
    if start_episode == 0:
        results = []
        step_logs = []
        start_episode = args.start_episode
    
    # Ensure at least one episode runs, even if checkpoint shows all episodes completed
    if start_episode >= args.num_episodes:
        logging.info(f"Loaded checkpoint with start_episode={start_episode} >= num_episodes={args.num_episodes}")
        logging.info("Forcing run of at least one episode (episode 0)")
        start_episode = 0
        
    for episode_idx in range(start_episode, args.num_episodes):
        logging.info(f'Episode {episode_idx + 1}/{args.num_episodes}')
        
        session_id = f'fixed_{episode_idx}'
        episode_step_logs = []
        
        try:
            reward = webshop_run(
                session_id,
                ob_embeddings,
                expert_demos,
                milestones,
                args,
                episode_step_logs
            )
        except Exception as e:
            logging.error(f"Episode {episode_idx} error: {e}")
            traceback.print_exc()
            reward = 0
        
        results.append(reward)
        step_logs.extend(episode_step_logs)
        
        # Save checkpoint after each episode completion
        save_checkpoint(experiment_name, episode_idx, results, step_logs)
        
        # Print statistics
        if (episode_idx + 1) % 10 == 0:
            avg_reward = sum(results) / len(results)
            success_rate = len([r for r in results if r == 1]) / len(results)
            logging.info(f'Episodes {episode_idx + 1}: avg_reward={avg_reward:.3f}, success_rate={success_rate:.3f}')

    
    avg_reward = sum(results) / len(results)
    success_rate = len([r for r in results if r == 1]) / len(results)
    logging.info(f'Final results: avg_reward={avg_reward:.3f}, success_rate={success_rate:.3f}')
    
    return results

def main():
    """Main function"""
    args = parse_args()
    logging.info(f"Arguments: {args}")
    
    # Load data
    try:
        print("Loading trajectory files from {}...".format(args.data_dir))
        expert_demos, milestones, ob_embeddings, _ = load_data(args)
    except Exception as e:
        logging.error(f"Error loading data: {e}")
        traceback.print_exc()
        sys.exit(1)
    
    # Run experiments
    results = run_episodes(args, expert_demos, milestones, ob_embeddings)
    
    print(f"Experiment completed, final results:")
    print(f"Average reward: {sum(results) / len(results):.3f}")
    print(f"Success rate: {len([r for r in results if r == 1]) / len(results):.3f}")

if __name__ == '__main__':
    main() 