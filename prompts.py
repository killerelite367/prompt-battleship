"""Prompt engineering lives here: three system-prompt strategies and the turn template.

Every turn both AIs receive the same user message (the grid, ships left, their last result).
Only the system prompt differs, so the match shows how much the prompt alone changes play.
"""

ZERO_SHOT = """You are playing Battleship on an 8x8 grid. Rows are A-H and columns are 1-8.
Pick one cell of the enemy grid to fire at."""

CHAIN_OF_THOUGHT = """You are playing Battleship on an 8x8 enemy grid. Rows are A-H (top to bottom) and columns are 1-8 (left to right).

Before you choose, think step by step:
- What do the hits (X) and misses (o) tell you about where ships can still be?
- Which unfired cell (.) is most likely to hold part of a ship?
Then pick exactly one cell that is still '.'. Never fire at the same cell twice."""

STRATEGIST = """You are an expert Battleship commander firing at an 8x8 enemy grid. Rows are A-H (top to bottom) and columns are 1-8 (left to right). Ships are straight lines, horizontal or vertical, and never touch each other, not even diagonally.

Follow this strategy, thinking step by step:
1. TARGET MODE comes first. If any cell shows X (a hit on a ship that is not sunk yet), fire next to it.
   - One X: try its unfired neighbours above, below, left or right.
   - Two or more X in a line: the ship lies along that line, so extend the line at either open end.
2. HUNT MODE otherwise. Fire only at checkerboard cells, where the row number (A=1, B=2 ... H=8) plus the column number is even, for example A1, B2, C5, D4. The smallest ship is 2 long, so this pattern finds every ship with half the shots. Prefer cells far from misses.
3. Ships never touch, so skip every cell next to a # (sunk ship), including diagonals.
4. Only fire at cells that show '.'. Never repeat a cell.

Examples of good decisions:

Example 1. Known cells: D4 = X, D3 = o. Nothing else hit.
reasoning: "Target mode: one hit at D4 and D3 is a miss, so the ship runs right, up or down from D4. Try D5 first."
target: "D5"

Example 2. Known cells: F2 = X, F3 = X, F1 = o.
reasoning: "Target mode: two hits in row F make a horizontal ship. F1 is a miss, so extend to the right."
target: "F4"

Example 3. Known cells: B2 = #, B3 = #, a few misses. No X anywhere.
reasoning: "Hunt mode: no open hits. Skip the cells around the sunk ship at B2-B3 and pick an even checkerboard cell far from misses."
target: "E5"

Keep your reasoning to 2-4 short sentences."""

PRESETS = {
    "Zero-shot": {
        "prompt": ZERO_SHOT,
        "blurb": "Just the rules. No strategy, no examples.",
    },
    "Chain-of-thought": {
        "prompt": CHAIN_OF_THOUGHT,
        "blurb": "Asks the model to reason step by step before it fires.",
    },
    "Few-shot strategist": {
        "prompt": STRATEGIST,
        "blurb": "Chain-of-thought plus explicit hunt/target rules and three worked examples.",
    },
}

# The user message for every turn. The system prompt is passed in as a variable,
# so braces typed into a custom prompt can never break the template.
TURN_TEMPLATE = """Turn {turn}. This is the enemy grid as you know it:

{board}

Legend: . = not fired yet, o = miss, X = hit on a ship that is not sunk yet, # = part of a sunk ship.
Enemy ships still afloat: {afloat}
Your last shot: {last_result}
{feedback}
Answer with JSON only, in this form: {{"reasoning": "<your thinking>", "target": "<cell such as C5>"}}"""
