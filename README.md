# HiPlan: Hierarchical Planning for LLM-Based Agents with Adaptive Global-Local Guidance

This repository contains the implementation of **HiPlan**, a hierarchical planning approach for improving agent performance on complex sequential tasks. The method combines milestone-based planning with step-wise guidance to achieve better results across different environments.

## Overview

HiPlan introduces a two-level hierarchical approach:

1. **Milestone-level Planning**: Generates high-level milestone sequences to break down complex tasks
2. **Step-wise Guidance**: Provides detailed hints for each action step based on retrieved similar experiences

The approach leverages demonstration retrieval and large language models to guide agent behavior at both planning levels.

## Environments

### 🛒 WebShop (`hiplan_webshop/`)
Hierarchical planning for online shopping tasks.


### 🏠 ALFWorld (`hiplan_alfworld/`)
Hierarchical planning for household tasks in interactive environments with dynamic milestone generation based on task requirements.

## Quick Start

### Prerequisites
- Python 3.8+
- OpenAI API key
- Environment-specific requirements (WebShop server or ALFWorld setup)

### Installation
```bash
# Choose your environment
cd hiplan_webshop  # or hiplan_alfworld

# Install dependencies
pip install -r requirements.txt

# Set API key
export OPENAI_API_KEY="your-api-key-here"
```

### Usage
```bash
# Full HiPlan (milestone + hints)
python main.py --with_milestone --with_hint

# Milestone only
python main.py --with_milestone

# Direct approach (baseline)
python main.py
```


## Directory Structure

```
hiplan_codes/
├── hiplan_webshop/          # WebShop implementation
│   ├── main.py              # Main evaluation script
│   ├── prompts/             # Prompt templates  
│   ├── data/                # Data processing utilities
│   ├── api/                 # LLM client interface
│   └── utils.py             # Utility functions
├── hiplan_alfworld/         # ALFWorld implementation
│   ├── main.py              # Main evaluation script
│   ├── prompts/             # Task-specific prompts
│   ├── data/                # Retrieval system
│   ├── config/              # Environment configuration
│   └── utils.py             # Data loading utilities
└── README.md                # This file
```

