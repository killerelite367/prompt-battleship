"""The players.

LLMPlayer   - an NVIDIA NIM model reached through LangChain (ChatNVIDIA). It asks for structured
              output (a Pydantic schema). If the model can't do that, it falls back to parsing
              JSON out of plain text. An invalid answer gets one retry with feedback; a second
              invalid answer is replaced by a random legal shot and counted against the player.
RandomBot / HuntTargetBot - scripted practice opponents with no LLM, for trying the app without a key.
"""
from __future__ import annotations

import concurrent.futures
import json
import random
import re
import time
from dataclasses import dataclass

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from battleship import ROWS, SIZE, Board, cell_name, parse_cell
from prompts import TURN_TEMPLATE

MODELS = [
    "meta/llama-3.1-8b-instruct",
    "meta/llama-3.1-70b-instruct",
    "meta/llama-3.3-70b-instruct",
    "mistralai/mixtral-8x7b-instruct-v0.1",
]


class Shot(BaseModel):
    """The structured answer every LLM player must return."""
    reasoning: str = Field(default="", description="Short step-by-step reasoning behind the shot.")
    target: str = Field(description="One cell to fire at, like C5: a row letter A-H then a column number 1-8.")


@dataclass
class Decision:
    cell: tuple[int, int]
    reasoning: str
    raw: str                 # what the model actually returned, for the replay log
    valid_first_try: bool
    fallback: bool           # True when a random shot replaced two invalid answers
    latency: float           # seconds spent deciding
    attempts: int


PROMPT = ChatPromptTemplate.from_messages([("system", "{system_prompt}"), ("human", TURN_TEMPLATE)])
_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=4)


def _with_timeout(fn, seconds: float):
    try:
        return _POOL.submit(fn).result(timeout=seconds)
    except concurrent.futures.TimeoutError:
        raise TimeoutError(f"The model did not answer within {seconds:.0f} seconds.") from None


def extract_shot(text: str) -> tuple[str, str | None]:
    """Pull (reasoning, target) out of a plain-text answer: JSON first, then the last cell mentioned."""
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            data = json.loads(m.group(0))
            if isinstance(data, dict) and data.get("target"):
                return str(data.get("reasoning", "")), str(data["target"])
        except json.JSONDecodeError:
            pass
    cells = re.findall(r"\b([A-Ha-h])\s?([1-8])\b", text)
    return text.strip()[:600], ("".join(cells[-1]) if cells else None)


class LLMPlayer:
    kind = "llm"

    def __init__(self, model: str, system_prompt: str, temperature: float = 0.3,
                 api_key: str | None = None, llm=None, timeout: float = 45, seed: int = 0):
        if llm is None:
            from langchain_nvidia_ai_endpoints import ChatNVIDIA
            llm = ChatNVIDIA(model=model, api_key=api_key, temperature=temperature, max_completion_tokens=400)
        self.system_prompt = system_prompt
        self.timeout = timeout
        self.rng = random.Random(seed)
        self.text_chain = PROMPT | llm | StrOutputParser()
        try:
            self.structured_chain = PROMPT | llm.with_structured_output(Shot)
        except Exception:            # model or wrapper without structured output support
            self.structured_chain = None

    def _ask(self, variables: dict) -> tuple[str, str | None, str]:
        if self.structured_chain is not None:
            try:
                out = _with_timeout(lambda: self.structured_chain.invoke(variables), self.timeout)
                if isinstance(out, Shot):
                    return out.reasoning, out.target, out.model_dump_json()
                if isinstance(out, dict) and out.get("target"):
                    return str(out.get("reasoning", "")), str(out["target"]), json.dumps(out)
            except TimeoutError:
                raise
            except Exception as e:
                if _is_fatal(e):
                    raise
                self.structured_chain = None  # this model can't do structured output; use text from now on
        text = _with_timeout(lambda: self.text_chain.invoke(variables), self.timeout)
        reasoning, target = extract_shot(text)
        return reasoning, target, text

    def decide(self, board: Board, turn: int, last_result: str) -> Decision:
        variables = {
            "system_prompt": self.system_prompt,
            "board": board.enemy_view(),
            "afloat": ", ".join(board.afloat()) or "none",
            "last_result": last_result,
            "turn": turn,
            "feedback": "",
        }
        t0 = time.perf_counter()
        reasoning, raw = "", ""
        for attempt in (1, 2):
            reasoning, target, raw = self._ask(variables)
            cell = parse_cell(target) if target else None
            if cell is None:
                why = f"'{target}' is not a cell on the board" if target else "no target cell was given"
            elif cell in board.shots:
                why = f"{cell_name(*cell)} was already fired at"
            else:
                return Decision(cell, reasoning, raw, attempt == 1, False, time.perf_counter() - t0, attempt)
            variables["feedback"] = (f"\nYOUR PREVIOUS ANSWER WAS INVALID: {why}. "
                                     "Choose a different cell that still shows '.'.\n")
        cell = self.rng.choice(board.unfired())
        note = f"[Invalid answer twice ({why}), so a random unfired cell was fired instead.]"
        return Decision(cell, f"{reasoning}\n{note}".strip(), raw, False, True, time.perf_counter() - t0, 2)


def _is_fatal(e: Exception) -> bool:
    """Errors that retrying in text mode won't fix: bad key, no credits, unknown model."""
    msg = str(e).lower()
    return any(k in msg for k in ("401", "403", "unauthorized", "forbidden", "api key", "402", "payment", "404", "not found"))


class RandomBot:
    """Practice opponent: fires at random unfired cells. Not an LLM."""
    kind = "bot"

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def decide(self, board: Board, turn: int, last_result: str) -> Decision:
        cell = self.rng.choice(board.unfired())
        return Decision(cell, "Random shot.", "", True, False, 0.0, 1)


class HuntTargetBot:
    """Practice opponent: the classic hunt/target algorithm with checkerboard parity. Not an LLM."""
    kind = "bot"

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def decide(self, board: Board, turn: int, last_result: str) -> Decision:
        open_hits = [c for c in board.shots if board.symbol(c) == "X"]
        free = set(board.unfired())
        if open_hits:
            cand = []
            rows = {r for r, _ in open_hits}
            cols = {c for _, c in open_hits}
            if len(open_hits) > 1 and len(rows) == 1:          # horizontal line
                r = rows.pop()
                cand = [(r, min(cols) - 1), (r, max(cols) + 1)]
            elif len(open_hits) > 1 and len(cols) == 1:        # vertical line
                c = cols.pop()
                cand = [(min(rows) - 1, c), (max(rows) + 1, c)]
            cand = [x for x in cand if x in free]
            if not cand:
                cand = [(r + dr, c + dc) for r, c in open_hits for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))]
                cand = [x for x in cand if x in free]
            if cand:
                cell = self.rng.choice(cand)
                return Decision(cell, "Target mode: firing next to an earlier hit.", "", True, False, 0.0, 1)
        sunk = [c for c in board.shots if board.symbol(c) == "#"]
        near_sunk = {(r + dr, c + dc) for r, c in sunk for dr in (-1, 0, 1) for dc in (-1, 0, 1)}
        parity = [x for x in free if (x[0] + x[1]) % 2 == 0 and x not in near_sunk]
        pool = parity or [x for x in free if x not in near_sunk] or list(free)
        cell = self.rng.choice(pool)
        return Decision(cell, "Hunt mode: checkerboard search.", "", True, False, 0.0, 1)
