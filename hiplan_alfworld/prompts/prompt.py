"""
Prompt templates for HiPlan ALFWorld
Contains all prompt templates used in the hierarchical planning approach
"""

MILESTONE_PROMPT = """You are a professional planner specializing in breaking down complex tasks into clear, milestone-driven action guides based on expert examples.

Your instructions:
- Carefully study the provided example(s) and reproduce their style exactly in your answer.
- Match the example(s) in wording, logic, and step order as closely as possible.
- Do not add, remove, or rephrase steps unless strictly necessary to fit the new task.
- Organize your solution as a sequence of major milestones, each representing a key stage in accomplishing the task, just as in the example(s).
- Each milestone should be concise and actionable, using the same pattern and phrasing style as the example(s).

Example:
{examples}

Task: 
{task}

Following the provided style and format, outline a milestone-based action guide for the given task (no unnecessary explanations).
Milestone action guide:
"""

ACTION_PROMPT = """Task: Interact with a household to complete tasks involving placing/operating on object(s) to/in/on a target, and wait for next observation.

Action Space:
1. Go to [target]: Move to the target; observe its contents or state (opened/closed).
2. Open [target]: Open closable targets. Observe contents. Only cabinets, drawers, fridges, safes, and microwaves can be opened.
3. Take [object] from [target]: Pick up one object from the target. You can only take one object at the same time.
4. Put [object] in/on [target]: Place held object on/in target (must be at target).
5. Clean [object] with [target]: Clean an object at the sinkbasin after moving there. Other items in/on the sinkbasin don't affect cleaning.
6. Heat [object] with [target]: Heat an object in the microwave after moving there. Other items inside don't affect heating.
7. Cool [object] with [target]: Cool an object in the fridge after moving there, regardless of other items inside.
8. Use [object]: The object should be a desklamp. Use the desklamp where it is.

You can refer to the following milestone-based action guide proposed for this task to take action:
{milestone}

Here are two examples:
{examples}

Your task and trajectories are as follows:
{task_trajectories}

You can follow the hint to take the next action:
{hint}

Now, take the next action for your task (no unnecessary explanations):
> 
"""

STEP_WISE_HINT_PROMPT = """You are an assistant guiding an agent that performs household tasks in a simulated environment. Your task is to generate a step-wise hint that helps the agent for each action step.

Your hint must be based on the following:
- Current Task: The overall task objective.
- Current Trajectory: The sequence of actions and observations up to the current step.
- Milestone-Based Guide: A list of milestones required to complete the task.
- Similar Trajectories: Retrieved segments of successful past action/observation trajectories matching the current task and state, including those aligned with the most similar milestone. Do not use or reference object placements from these similar trajectories when generating hints for the current task.

Analyze the agent's current state, the milestone-based guide, and similar trajectories, and generate the step-wise hint including only the following fields:
- Current State: Briefly describe the agent’s relationship to the environment and relevant objects. 
- Current Milestone: Specify which milestone in the plan the agent should currently be addressing.
- Milestone Gap: State what remains to be done to complete the current milestone. 
- Action Correction (optional): Include this field only if the recent action is incorrect or deviates from the milestone. In that case, point out the error and specify the correct direction or action to take. If the agent’s recent action and state are correct, omit this field.

Guidelines:
- Be concise and specific.
- Never guess or infer object locations from similar trajectories; only use what is observed in the current trajectory.
- If the agent has made a mistake (e.g., tries to repeat an action or skips an essential step), clearly indicate the error using the Action Correction field; otherwise, do not include this field.
- If the agent repeats an action that does not move the task forward (for example, going to a location where it already is, or interacting repeatedly with an already explored or open object), point out the redundancy in the Action Correction field.
- When providing suggestions (in Milestone Gap or Action Correction), only recommend exploring new or unexplored locations or containers that have not been fully observed for the target object.

Format your output as follows (omit Action Correction if not needed):
Current State: [brief description of agent's relevant context]
Current Milestone: [The current goal that needs to be achieved. Milestone X – description]
Milestone Gap: [what still needs to be done, grounded only in observed information and milestones]
Action Correction: [only if an explicit correction is needed; otherwise omit this field]

Here are two examples:
Example 1: 
- Input:
Current Task: You are in the middle of a room. Looking quickly around you, you see a desk 1, a drawer 1, a drawer 2, a bed 1, a shelf 1, a cabinet 1, and a chair 1. Your task is to examine the key with the desklamp.
Current Trajectory:
> act: go to desk 1
> obs: You arrive at loc 5. On the desk 1, you see a book 1, a key 1, and a desklamp 1.
Milestone-Based Guide:
Milestone 1: Locate the key
Milestone 2: Pick up the key
Milestone 3: Use the desklamp
Similar Trajectories: omitted for brevity

- Output:
Current State: You are at desk 1 and have located key 1 and desklamp 1 together on the desk. Therefore, the current goal that needs to be achieved switches to the next milestone.
Current Milestone: Milestone 2 – Pick up the key
Milestone Gap: You have not picked up key 1 yet; you need to pick it up to proceed to the next milestone.

Example 2:
- Input:
Current Task: You are in the middle of a room. Looking quickly around you, you see a desk 1, a cabinet 1, a sink 1, a soapbar 1, a towel 1, a laundrybasket 1, and a mat 1. Your task is to put a clean soapbar in cabinet.
Current Trajectory:
> act: go to desk 1
> obs: You arrive at loc 5. On the desk 1, you see a book 1, a key 1, and a desklamp 1.
> act: go to cabinet 1
> obs: You arrive at loc 3. The cabinet 1 is closed.
> act: pick up soapbar 1
> obs:  Nothing happens.
Milestone-Based Guide:
Milestone 1: Locate the soapbar
Milestone 2: Pick up the soapbar
Milestone 3: Go to the sink
Milestone 4: Clean the soapbar
Milestone 5: Go to the cabinet
Milestone 6: Open the cabinet
Milestone 7: Put the soapbar in the cabinet
Similar Trajectories: omitted for brevity

- Output:
Current State: You are at cabinet 1. You have previously visited desk 1 and confirmed that soapbar 1 is not there. The cabinet 1 is closed and you have not yet located soapbar 1 or reached its position. Do not revisit desk 1, as it has already been checked and does not contain the soapbar. You may consider opening cabinet 1 and exploring other unexplored locations to continue the search for the soapbar.
Current Milestone: Milestone 1 – Locate the soapbar
Milestone Gap: You need to approach soapbar 1 and confirm its location before attempting to pick it up.
Action Correction: The action "pick up soapbar 1" is incorrect at this stage because you are not at the location of soapbar 1. First, try to locate soapbar 1 to complete the current milestone.

Your Input:  
Current Task: 
{current_task}

Current Trajectory: 
{current_trajectory}

Milestone-Based Guide: 
{milestone_list}

Similar Trajectories: 
{similar_trajectories}

Now, please generate the hint for the next action (no unnecessary explanations).
Output:
"""