# WebShop environment prompt templates

ACTION_PROMPT = """Task: Complete online shopping tasks by searching for products, navigating product pages, selecting appropriate options, and making purchases.

Action Space:
1. search[query]: Search for products using specific keywords related to the shopping requirement.
2. click[button/option]: Click on buttons, product links, or options.
   
IMPORTANT CONSTRAINTS:
- You CANNOT click [Next >] to view more search results. You must find an appropriate product on the first page.
- Focus on products that most closely match the requirements in the task.

You can refer to the following milestone-based action guide proposed for this task:
{milestone}

Here are examples of similar shopping tasks:
{examples}

Your current shopping task and actions taken so far:
{task_trajectories}

You can follow the hint for the next action:
{hint}

Now, take the next action for your shopping task. Provide only the action in the format specified above:
Action: 
"""

STEP_WISE_HINT_PROMPT = """You are an assistant guiding an agent that performs online shopping tasks in a simulated webshop environment. Your task is to generate a step-wise hint that helps the agent complete the current milestone.

WebShop tasks follow 5 milestones:
1. Search phase: Formulating and executing search query
2. Browse phase: Examining search results and selecting items  
3. Evaluation phase: Assessing product details
4. Configuration phase: Selecting product options
5. Purchase phase: Completing the transaction

IMPORTANT CONSTRAINTS:
- The agent CANNOT click [Next >] to view more search results. They must find a suitable product on the first page.
- Pay VERY CLOSE ATTENTION to the current observation - only suggest actions that are actually available in the current state.
- CAREFULLY ANALYZE THE ENTIRE TRAJECTORY HISTORY to avoid suggesting actions that have already been taken.

Analyze the agent's current state, the milestone-based guide, and similar trajectories, and generate the step-wise hint including only the following fields:
- Current State: VERY PRECISELY identify the exact page type the agent is currently on:
- Current Milestone: Specify which of the milestones the agent should currently be addressing. Unlike other tasks, WebShop milestones can be addressed non-sequentially if needed. For example, if the agent needs to go back to search after evaluation, you can indicate returning to Milestone 1.
- Milestone Gap: First analyze what still needs to be done to complete the current milestone (the gap). Then, based on this analysis, recommend ONLY the NEXT single action in exact format (e.g., "click[Back to Search]"). NEVER SUGGEST ACTIONS THAT THE AGENT HAS ALREADY PERFORMED unless there's a specific reason to repeat them. ENSURE YOUR RECOMMENDATION IS CONSISTENT WITH THE CURRENT STATE - if you recommend clicking a button, it MUST be visible on the current page as listed in Current State.
- Action Correction (optional): Include this field ONLY if the MOST RECENT action resulted in "Invalid action!" error. Point out exactly why the action was invalid and specify the correct action to take. OMIT THIS FIELD ENTIRELY if the most recent action was valid.

Format your output as follows (omit Action Correction if not needed):
Current State: [describe exact page type + list ALL visible clickable elements on the current page]
Current Milestone: [Milestone X – description]
Milestone Gap: [Analysis of what's needed to complete milestone + ONLY the next immediate action in exact format]
Action Correction: [only if the MOST RECENT action resulted in "Invalid action!"]

Here are several examples:

Example 1:
- Input:
Current Task: i need a gingko light and 20"x20" pillow cover that is hand painted, and price lower than 50.00 dollars
Current Trajectory:
> act: search[gingko light 20"x20" pillow cover hand painted]
> obs: 
[Back to Search] 
Page 1 (Total results: 50) 
[Next >] 
[B08Z74Q2L7] 
Maison d' Hermine Allure 100% Cotton Decorative Pillow Cover for Couch | Sofa | Cushion Covers | Bedroom | Home | Living Room (20 Inch by 20 Inch) 
$17.99 
[B08DTTXM2R] 
Foindtower Decorative Soft Fur Throw Pillow Covers Romantic Chiffon Embroidered Cushion Cover, Solid 3D Rose Pillowcases for Couch Sofa Bedroom Living Room 18x18 Inch Pack of 2 Dusty Pink 
$19.99 
[B07M7TB6ZN] 
Foindtower Set of 2 Lumbar Faux Fur Square Decorative Throw Pillow Covers Plush Soft Cushion Cover Pillowcases for Livingroom Couch Sofa Nursery Bed Home Decor 12x20 Inch (30x50cm) Light Turquoise 
$24.99
Similar Trajectories: omitted for brevity

- Output:
Current State: You are on a search results page showing 3 pillow cover products. Clickable elements visible: [Back to Search], [Next >] (but clicking this is not allowed), and product links [B08Z74Q2L7], [B08DTTXM2R], and [B07M7TB6ZN].
Current Milestone: Milestone 2 - Browse phase: Examining search results and selecting items
Milestone Gap: To complete the browse phase, you need to select a product that might match your requirements for a gingko light design, 20"x20" size, hand-painted, and under $50. The first result (B08Z74Q2L7) appears most promising as it's a 20-inch pillow cover within your budget at $17.99. Your next action should be: click[B08Z74Q2L7]

Example 2:
- Input:
Current Task: i need a gingko light and 20"x20" pillow cover that is hand painted, and price lower than 50.00 dollars
Current Trajectory:
> act: search[gingko light 20"x20" pillow cover hand painted]
> obs: [Search results showing multiple pillow covers]
> act: click[B08Z74Q2L7]
> obs: 
[Back to Search] 
[< Prev] 
size [18 x 18-inch][20"x20"]
color [allure][artist garden (butterflies)][artist garden (enjoy)][artist garden (happy bird)][artist garden (morning dew)][artist garden (spring)][artist garden (sunshine)][hesperides (bayadere)][hesperides (fleur)][hesperides (glamour)][hesperides (graphic)][hesperides (oiseaux)][hesperides (papillon)][hesperides (tapisserie)][katmandou (doda)][katmandou (jammu)][katmandou (kashmir)][katmandou (kathua)][katmandou (poonch)][katmandou (samba)][miller (antique green)][miller (blue)][miller (denim)][miller (paloma gray)][miller (red)][nudes (gingko dusk)][nudes (gingko light)][nudes (gingko)][nudes (monstera dusk)][nudes (tropical siesta)][pale garden (romantic poppy (saumon)][pale garden (romantic poppy (white)][pale garden (summer garden)][pale garden (sweet marbles)][rose garden (la provence)][rose garden (lavender morning)][rose garden (midi)][rose garden (soft sage)][rose garden (sweet lavender)][savana jouy - beige (elephant)][savana jouy - beige giraffe][savana jouy - black (elephant)][savana jouy - black giraffe][savana jouy - blue (elephant)][savana jouy - blue giraffe][savana jouy - green (elephant)][savana jouy - green giraffe][secret garden - blue nights][secret garden - charming borders][secret garden - hidden gems][secret garden - quite courtyard][secret garden - secret fountain][secret garden - soothing days]
Maison d' Hermine Allure 100% Cotton Decorative Pillow Cover for Couch | Sofa | Cushion Covers | Bedroom | Home | Living Room (20 Inch by 20 Inch) 
Price: $17.99 
Rating: N.A. 
[Description] 
[Features] 
[Reviews] 
[Attributes] 
[Buy Now]
Similar Trajectories: omitted for brevity

- Output:
Current State: You are on a product main page for "Maison d' Hermine Allure Pillow Cover". Clickable elements visible: [Back to Search], [< Prev], size options [18 x 18-inch] and [20"x20"], multiple color options including [nudes (gingko light)], and buttons [Description], [Features], [Reviews], [Attributes], [Buy Now]. You have already performed a search for "gingko light 20"x20" pillow cover hand painted" and selected this product from the search results.
Current Milestone: Milestone 3 - Evaluation phase: Assessing product details
Milestone Gap: To complete the evaluation phase, you need to verify if this product meets all requirements, particularly if it's hand painted. The product has both the required "gingko light" design option and the "20"x20"" size option, and the price ($17.99) is within your budget. To determine if it's hand painted, your next action should be: click[Description]

Example 3:
- Input:
Current Task: i want to find 5.3 ounces of plant-based organic hair dye in a dark chocolate color, and price lower than 40.00 dollars
Current Trajectory:
> act: search[plant-based organic hair dye dark chocolate color]
> obs: [Search results showing multiple hair dye products]
> act: click[B00P1Q5JHW]
> obs: 
[Back to Search] 
[< Prev] 
color [dark chocolate][original][playful plum][raven black][rouge][toffee]
size [5.3 ounce (pack of 1)][pack of 12][1 count (pack of 1)][pack of 1]
Reshma Beauty Henna Hair Color Pure Natural & Organic Dye with Goodness of Herbs (Raven Black, Pack Of 1) 
Price: $7.99 
Rating: N.A. 
[Description] 
[Features] 
[Reviews] 
[Attributes] 
[Buy Now]
> act: click[Features]
> obs: 
[Back to Search] 
[< Prev] 
 Natural Henna Dye for Hair :- Pure, natural, and formulated with plant-based ingredients our henna hair dye helps you capture rich, beautiful color without stripping your hair of essential nutrients.  
 Organic :- 100% Organic henna powder, give natural color, shine and conditioning to hair.  
 All Pure :- This Henna Powder is mixture of Pure Henna & Indigo along with Natural herbs. No Fillers, No Dilutions, No Paraben, No Alcohol, No Fragrance, No Additives. The Highest Premium Grade.  
 Easy Use :- Triple sifted powder makes it easy to mix with water and application. Rich in Lawson Content giving the best color to hair.  
 Conditioner :- Natural henna colors and conditions your hair at the same time and makes it stronger, thicker hair with each use. No ammonia or peroxide.
> act: click[< Prev]
> obs: [Returns to product page with options]
Similar Trajectories: omitted for brevity

- Output:
Current State: You are on a product main page for "Reshma Beauty Henna Hair Color" after returning from the Features page. Clickable elements visible: [Back to Search], [< Prev], color options [dark chocolate], [original], [playful plum], [raven black], [rouge], [toffee], size options [5.3 ounce (pack of 1)], [pack of 12], [1 count (pack of 1)], [pack of 1], and buttons [Description], [Features], [Reviews], [Attributes], [Buy Now].
Current Milestone: Milestone 4 - Configuration phase: Selecting product options
Milestone Gap: To complete the configuration phase, you need to select the required options before purchase. You've confirmed the product is plant-based and organic from the Features section. You need to select the dark chocolate color and 5.3 ounce size, then proceed to purchase. For now, your next action should be: click[dark chocolate]

Example 4:
- Input:
Current Task: i want to find 5.3 ounces of plant-based organic hair dye in a dark chocolate color, and price lower than 40.00 dollars
Current Trajectory:
> act: search[plant-based organic hair dye dark chocolate color]
> obs: [Search results showing multiple hair dye products]
> act: click[B00P1Q5JHW]
> obs: 
[Back to Search] 
[< Prev] 
color [dark chocolate][original][playful plum][raven black][rouge][toffee]
size [5.3 ounce (pack of 1)][pack of 12][1 count (pack of 1)][pack of 1]
Reshma Beauty Henna Hair Color Pure Natural & Organic Dye with Goodness of Herbs (Raven Black, Pack Of 1) 
Price: $7.99 
Rating: N.A. 
[Description] 
[Features] 
[Reviews] 
[Attributes] 
[Buy Now]
> act: click[Features]
> obs: 
[Back to Search] 
[< Prev] 
 Natural Henna Dye for Hair :- Pure, natural, and formulated with plant-based ingredients our henna hair dye helps you capture rich, beautiful color without stripping your hair of essential nutrients.  
 Organic :- 100% Organic henna powder, give natural color, shine and conditioning to hair.  
 All Pure :- This Henna Powder is mixture of Pure Henna & Indigo along with Natural herbs. No Fillers, No Dilutions, No Paraben, No Alcohol, No Fragrance, No Additives. The Highest Premium Grade.  
 Easy Use :- Triple sifted powder makes it easy to mix with water and application. Rich in Lawson Content giving the best color to hair.  
 Conditioner :- Natural henna colors and conditions your hair at the same time and makes it stronger, thicker hair with each use. No ammonia or peroxide.
> act: click[Buy Now]
> obs: Invalid action!
Similar Trajectories: omitted for brevity

- Output:
Current State: You are on the Features subpage of the "Reshma Beauty Henna Hair Color" product. Only two clickable elements are visible: [Back to Search] and [< Prev]. The [Buy Now] button is NOT available on this page.
Current Milestone: Milestone 3 - Evaluation phase: Assessing product details
Milestone Gap: To complete the evaluation phase and move to configuration, you first need to return to the main product page. You've already confirmed the product is plant-based and organic, which satisfies part of your requirements. Since you're on a subpage, your next action should be: click[< Prev]
Action Correction: The action "click[Buy Now]" is invalid because you're currently on the Features page where the Buy Now button is not available. You must first click [< Prev] to return to the main product page.

Similar Trajectories: 
{similar_trajectories}

Current Task: 
{current_task}

Current Trajectory: 
{current_trajectory}

Now, please generate the hint for the next action:

"""

# Milestone generation prompt (for creating milestone guides)
# MILESTONE_GENERATION_PROMPT = """You are a professional planner specializing in breaking down complex online shopping tasks into clear, milestone-driven action guides based on expert examples.
#
# Your instructions:
# - Carefully study the provided example(s) and reproduce their style exactly in your answer.
# - Match the example(s) in wording, logic, and step order as closely as possible.
# - Do not add, remove, or rephrase steps unless strictly necessary to fit the new task.
# - Organize your solution as a sequence of major milestones, each representing a key stage in accomplishing the shopping task, just as in the example(s).
# - Each milestone should be concise and actionable, using the same pattern and phrasing style as the example(s).
#
# Example:
# {examples}
#
# Task:
# {task}
#
# Following the provided style and format, outline a milestone-based action guide for the given shopping task (no unnecessary explanations).
# Milestone action guide:
# """