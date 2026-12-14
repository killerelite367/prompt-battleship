import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from agents import HuntTargetBot, LLMPlayer, RandomBot, extract_shot
from battleship import FLEET, SIZE, Board, parse_cell, random_fleet
from game import Match, match_from_replay, report_markdown


def fake_llm(*answers):
    return GenericFakeChatModel(messages=iter([AIMessage(content=a) for a in answers]))


def test_parse_cell():
    assert parse_cell("c5") == (2, 4)
    assert parse_cell(" H8 ") == (7, 7)
    assert parse_cell("I1") is None and parse_cell("A9") is None and parse_cell("A0") is None


def test_fleet_rules():
    for seed in range(50):
        fleet = random_fleet(random.Random(seed))
        cells = [parse_cell(c) for s in fleet for c in s["cells"]]
        assert len(cells) == len(set(cells)) == sum(n for _, n in FLEET)
        assert all(0 <= r < SIZE and 0 <= c < SIZE for r, c in cells)
        for i, a in enumerate(fleet):          # ships never touch
            for b in fleet[i + 1:]:
                for x in a["cells"]:
                    for y in b["cells"]:
                        (r1, c1), (r2, c2) = parse_cell(x), parse_cell(y)
                        assert max(abs(r1 - r2), abs(c1 - c2)) > 1


def test_fire_and_view():
    b = Board([{"name": "Destroyer", "cells": ["A1", "A2"]}])
    assert b.fire(parse_cell("B1")) == ("miss", None)
    assert b.fire(parse_cell("A1")) == ("hit", "Destroyer")
    assert b.symbol(parse_cell("A1")) == "X"
    assert b.fire(parse_cell("A2")) == ("sunk", "Destroyer")
    assert b.symbol(parse_cell("A1")) == "#" and b.all_sunk()
    assert "A   # # ." in b.enemy_view() and "B   o" in b.enemy_view()
    with pytest.raises(ValueError):
        b.fire(parse_cell("A1"))


def test_extract_shot():
    assert extract_shot('{"reasoning": "hunt", "target": "D4"}') == ("hunt", "D4")
    assert extract_shot('Sure! ```json\n{"reasoning":"x","target":"e5"}\n```')[1] == "e5"
    assert extract_shot("I considered A1 but I will fire at G7.")[1] == "G7"
    assert extract_shot("no idea")[1] is None


def test_llm_valid_answer():
    b = Board(random_fleet(random.Random(1)))
    p = LLMPlayer("fake", "prompt with {braces} inside", llm=fake_llm('{"reasoning": "centre", "target": "D4"}'))
    d = p.decide(b, 1, "None yet")
    assert d.cell == (3, 3) and d.valid_first_try and not d.fallback and d.reasoning == "centre"


def test_llm_retry_then_valid():
    b = Board(random_fleet(random.Random(1)))
    b.fire(parse_cell("D4"))
    p = LLMPlayer("fake", "p", llm=fake_llm('{"target": "D4"}', '{"target": "D5"}'))
    d = p.decide(b, 2, "x")
    assert d.cell == (3, 4) and not d.valid_first_try and not d.fallback and d.attempts == 2


def test_llm_invalid_twice_falls_back():
    b = Board(random_fleet(random.Random(1)))
    p = LLMPlayer("fake", "p", llm=fake_llm("I like Z9", "still Z9"))
    d = p.decide(b, 1, "x")
    assert d.fallback and d.cell in b.unfired() and "random" in d.reasoning


def test_feedback_reaches_model():
    b = Board(random_fleet(random.Random(1)))
    b.fire(parse_cell("A1"))
    llm = fake_llm('{"target": "A1"}', '{"target": "B2"}')
    seen = []
    orig = llm._generate
    def spy(messages, *a, **k):
        seen.append(messages[-1].content)
        return orig(messages, *a, **k)
    object.__setattr__(llm, "_generate", spy)
    LLMPlayer("fake", "p", llm=llm).decide(b, 2, "x")
    assert "INVALID" not in seen[0] and "A1 was already fired at" in seen[1]


def test_bot_match_and_replay_roundtrip():
    m = Match([RandomBot(1), HuntTargetBot(2)], [{"name": "Alpha", "strategy": "r"}, {"name": "Bravo", "strategy": "h"}], seed=7)
    while not m.done:
        m.step()
    assert m.boards[1 - m.winner].all_sunk()
    assert m.stats(0)["shots"] + m.stats(1)["shots"] == len(m.moves)
    data = json.loads(json.dumps(m.to_dict()))
    r = match_from_replay(data)
    while not r.done:
        r.step()
    assert [x["cell"] for x in r.moves] == [x["cell"] for x in m.moves] and r.winner == m.winner
    assert "| 1 |" in report_markdown(m)


def test_hunt_target_beats_random_on_average():
    wins = 0
    for s in range(20):
        m = Match([RandomBot(s), HuntTargetBot(s)], [{"name": "A", "strategy": "r"}, {"name": "B", "strategy": "h"}], seed=s, first=s % 2)
        while not m.done:
            m.step()
        wins += m.winner == 1
    assert wins >= 15


def test_chatnvidia_builds_offline():
    # Building the player must never crash, even with no network. (Structured output asks NVIDIA
    # about the model while it is set up, so without network it quietly falls back to text mode.)
    p = LLMPlayer("meta/llama-3.1-8b-instruct", "p", api_key="nvapi-test")
    assert p.text_chain is not None
