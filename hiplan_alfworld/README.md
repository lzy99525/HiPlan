# HiPlan: Hierarchical Planning for ALFWorld

This repository contains the implementation of **HiPlan**, a hierarchical planning approach for household tasks in the ALFWorld environment. HiPlan combines milestone-based planning with step-wise guidance to improve agent performance on complex sequential tasks.

## Overview

HiPlan introduces a two-level hierarchical approach:

1. **Milestone-level Planning**: Generates high-level milestone sequences to break down complex tasks
2. **Step-wise Guidance**: Provides detailed hints for each action step based on retrieved similar experiences

The method leverages demonstration retrieval and large language models to guide agent behavior at both planning levels.

## Features

- **Hierarchical Planning**: Combines high-level milestone generation with step-wise action guidance
- **Demonstration Retrieval**: Retrieves similar past experiences based on task and milestone similarity
- **Flexible Configuration**: Supports different combinations of milestone planning and step-wise hints


## Installation

### Prerequisites

1. Install ALFWorld following the [official instructions](https://github.com/alfworld/alfworld)
2. Set up the ALFWorld data directory and update the `ALFWORLD_DATA` environment variable

### Setup

```bash
# Clone the repository
git clone <repository-url>
cd hiplan_alfworld

# Install dependencies
pip install -r requirements.txt

# Set environment variables
export ALFWORLD_DATA=/path/to/alfworld_data
export OPENAI_API_KEY=your_openai_api_key
```

## Data Preparation

The HiPlan method requires:

1. **Processed Demonstrations**: Expert trajectories in JSON format
2. **Milestone Data**: Extracted milestone sequences for each demonstration
3. **Pre-computed Embeddings**: Sentence embeddings for retrieval

## Usage

### Basic Usage

Run HiPlan with milestone planning and step-wise hints:

```bash
python main.py --with_milestone --with_hint \
    --data_dir ./data/processed_data \
    --milestone_dir ./data/milestone_list \
    --emb_dir ./data/embeddings
```

### Configuration Options

- `--with_milestone`: Enable milestone-based planning
- `--with_hint`: Enable step-wise hint generation  
- `--demo_K`: Number of demonstrations to retrieve (default: 2)
- `--trajectory_K`: Number of trajectory segments for milestone retrieval (default: 2)

### Ablation Studies

Run different ablations:

```bash
# Direct approach (no milestone, no hint)
python main.py

# Milestone only
python main.py --with_milestone

# Full HiPlan (milestone + hint)
python main.py --with_milestone --with_hint
```


## Architecture

### Core Components

- `main.py`: Main evaluation script
- `data/retrieval.py`: Demonstration retrieval system
- `prompts/prompt.py`: Prompt templates
- `utils.py`: Data loading utilities
- `config/base_config.yaml`: ALFWorld environment configuration

### Method Flow

1. **Task Initialization**: Load task from ALFWorld environment
2. **Demonstration Retrieval**: Find similar demonstrations based on initial observation
3. **Milestone Generation**: Generate milestone sequence using retrieved examples (if enabled)
4. **Action Loop**: For each step:
   - Retrieve milestone-specific demonstrations (if using hints)
   - Generate step-wise hint (if enabled)
   - Generate next action using LLM
   - Execute action in environment
   - Update trajectory history


## License

This project is licensed under the MIT License - see the LICENSE file for details.

