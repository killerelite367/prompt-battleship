# Prompt Battleship

**Two AI admirals play Battleship. Same model, different prompts.**

Prompt Battleship is a Streamlit app that turns prompt engineering into a contest. Two LLM players run on
NVIDIA NIM (Llama 3.1 by default) and take turns firing at each other's hidden fleet. The only difference
between them is how they are prompted. Every shot comes with the model's own reasoning, and the scoreboard
shows which prompting strategy actually plays better.

Mini project for NVIDIA DLI's *Building LLM Applications with Prompt Engineering*.

**Live app:** https://prompt-battleship-ai.streamlit.app

## What you see

- Both enemy grids, updated shot by shot: misses, hits, sunk ships, and the latest shot outlined.
- Each AI's reasoning for its latest shot, side by side.
- Per-player shots, hit rate and **invalid answers** (times the model named an impossible or repeated cell).
- A winner banner, a downloadable replay (`.json`) and a match report (`.md`).
- Editable system prompts, so you can write your own strategy and pit it against the presets.

## The prompt strategies

| Strategy | What the system prompt contains |
|---|---|
| **Zero-shot** | Only the rules. No strategy, no examples. |
| **Chain-of-thought** | The rules, plus "think step by step" questions to work through before firing. |
| **Few-shot strategist** | Chain-of-thought plus explicit hunt/target rules, checkerboard search, and three worked examples. |

Both players get the **same user message** every turn (the grid as text, the ships still afloat and their last
result), so the system prompt is the only variable. With *Mirror fleets* on, both sides also hide the same
ship layout, so neither side is luckier.

## How it maps to the course

| Course topic | Where it is in the code |
|---|---|
| NVIDIA LLM NIM with Llama 3.1 | `ChatNVIDIA` in `agents.py` |
| System messages and personas | The three presets in `prompts.py` |
| Few-shot prompting | The worked examples in the *Few-shot strategist* prompt |
| Chain-of-thought prompting | *Chain-of-thought* and *Few-shot strategist* presets, plus the `reasoning` field |
| Prompt templates | `ChatPromptTemplate` with the turn template in `prompts.py` |
| LangChain Expression Language (LCEL) | `PROMPT \| llm.with_structured_output(Shot)` chains in `agents.py` |
| Structured output with Pydantic | The `Shot` model (`reasoning`, `target`), with a JSON-parsing fallback |
| Iterative prompting | An invalid answer is sent back to the model with the reason, for one retry |

## Run it on your computer

1. **Get a free NVIDIA API key.** Sign in at [build.nvidia.com](https://build.nvidia.com), open any model page
   (for example *llama-3.1-8b-instruct*), click **Get API Key**, and copy the key that starts with `nvapi-`.
2. **Install and start:**

   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate

   pip install -r requirements.txt
   copy .env.example .env      # Windows  (macOS / Linux: cp .env.example .env)
   # open .env and paste your key after NVIDIA_API_KEY=
   streamlit run app.py
   ```

3. In the sidebar choose **Live LLM match**, pick a strategy and model for each side, then press
   **New match** and **Auto-play**.

No key yet? Choose **Practice bots (no API key)** to see the game with two scripted players. They are not
LLMs: one fires at random and one uses a hunt-and-target algorithm.

Free NVIDIA keys have a per-minute request limit. If calls start failing, raise **Pause between shots**.

## Put it online with Streamlit Community Cloud

1. Push this folder to a GitHub repository. `.env` is in `.gitignore`, so your key is never uploaded.
2. At [share.streamlit.io](https://share.streamlit.io), click **Create app**, choose the repository and set
   the main file to `app.py`.
3. **Decide who pays for the model calls:**
   - **Visitors bring their own key (safest).** Add no secret. Visitors paste their own key in the sidebar,
     or watch a replay.
   - **Use your key.** In the app's **Settings → Secrets**, add `NVIDIA_API_KEY = "nvapi-…"`. Anyone with the
     link can then run matches on your credits.
4. **Add a replay for visitors.** Play a match, click **Download replay**, put the file in the `replays/`
   folder and push. Visitors can then watch that match under **Watch a replay** without any key.

## UI design

The interface follows a design system generated with the
[ui-ux-pro-max](https://github.com/nextlevelbuilder/ui-ux-pro-max-skill) skill:

- **Style:** Dark Mode (OLED). Slate backgrounds, high-contrast text and a green accent for actions and live status.
- **Fonts:** the "Gaming Bold" pairing, Russo One for headings and Chakra Petch for text, set in `.streamlit/config.toml`.
- **Accessibility:** hits, misses and sunk ships differ by shape as well as colour (dot, cross, hatched cross),
  with a legend. Each shot is announced through one `role="status"` line, the AI shows a busy state while
  the model is thinking, buttons are at least 44px tall, and animations switch off for people who prefer reduced motion.

## Project structure

```
app.py          Streamlit interface: setup sidebar, live boards, reasoning, auto-play loop, downloads
agents.py       LLM player (ChatNVIDIA, structured output, fallback parsing, retry) and practice bots
prompts.py      The three system-prompt strategies and the per-turn prompt template
game.py         Match flow, statistics, replay save/load, match report
battleship.py   Board, fleet placement (ships never touch) and the text grid the models read
tests/          pytest suite, using fake chat models (no API key needed)
replays/        Saved matches to show in "Watch a replay"
```

Run the tests with `pytest -q`.

## Ideas to extend

- Add a fourth strategy, such as a persona ("a reckless pirate captain") or self-critique.
- Give each AI a **tool** that lists the legal cells or scores candidate cells, as in the course's agents module.
- Pit two different models against each other with the same prompt.
- Play best-of-five and chart win rates per strategy.
