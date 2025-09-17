# Hierarchical Planning for WebShop

This repository contains the implementation of our hierarchical planning method for the WebShop environment. The method uses milestone-based planning combined with step-wise hints to improve agent performance in online shopping tasks.

## Overview

Our method combines milestone-based planning with step-wise hints to improve agent performance in online shopping tasks. The approach includes:

1. **Milestone-based Action Guidance**: Structured planning using predefined shopping milestones
2. **Step-wise Hint Generation**: Context-aware hints for each action step  
3. **Demonstration Retrieval**: Finding relevant examples from expert trajectories

## Method

Our approach follows a hierarchical planning strategy with 5 standard milestones:

1. **Search Phase**: Formulate and execute search queries based on task requirements
2. **Browse Phase**: Examine search results and select appropriate items
3. **Evaluation Phase**: Assess product details to verify requirements match
4. **Configuration Phase**: Select appropriate product options (size, color, etc.)
5. **Purchase Phase**: Complete the transaction

Each phase is guided by retrieved demonstrations and step-wise hints to improve action selection.

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd hiplan_webshop
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up OpenAI API key:
```bash
export OPENAI_API_KEY="your-api-key-here"
```

## Data Preparation

1. **Prepare Expert Trajectories**: Place your expert trajectory JSON files in `data/expert_trajs/`. Each file should contain:

2. **Generate Embeddings and Milestones**:
```bash
python data/prepare_data.py
```

This will create:
- `data/embeddings/webshop_obs_embedding.npy`: Task instruction embeddings
- `data/milestone_list/*.json`: Milestone files for each trajectory

## Usage

### Basic Usage

Run with both milestone guidance and step-wise hints:
```bash
python main.py --data_dir ./data/expert_trajs --with_milestone --with_hint --num_episodes 200
```


## Prerequisites

1. **WebShop Environment**: Set up the WebShop server locally:
   - Follow WebShop installation instructions
   - Start server at `http://localhost:3000`
   - Or set `WEBSHOP_URL` environment variable

2. **OpenAI API**: 
   - Get API key from OpenAI
   - Set `OPENAI_API_KEY` environment variable
   - Or modify `api/llm_client.py` to use other LLMs


   