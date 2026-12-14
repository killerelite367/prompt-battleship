"""A match between two players, plus saving and replaying it."""
from __future__ import annotations

import random
from datetime import datetime

from battleship import Board, cell_name, parse_cell, random_fleet


class Match:
    """Player 0 fires at board 1 and player 1 fires at board 0, taking turns."""

    def __init__(self, players, meta: list[dict], seed: int, mirror: bool = True, first: int = 0, fleets=None):
        rng = random.Random(seed)
        if fleets is None:
            f0 = random_fleet(rng)
            fleets = [f0, f0 if mirror else random_fleet(rng)]
        self.fleets = fleets
        self.boards = [Board(fleets[0]), Board(fleets[1])]
        self.players = players
        self.meta = meta            # per player: name, strategy, model, prompt, temperature
        self.seed, self.mirror, self.first = seed, mirror, first
        self.current = first
        self.moves: list[dict] = []
        self.last_result = ["None yet (this is your first shot).", "None yet (this is your first shot)."]
        self.winner: int | None = None

    @property
    def done(self) -> bool:
        return self.winner is not None

    def shots_by(self, p: int) -> int:
        return sum(1 for m in self.moves if m["player"] == p)

    def step(self) -> dict:
        """Play one shot for whoever's turn it is. Raises if the player's model call fails."""
        p = self.current
        target_board = self.boards[1 - p]
        d = self.players[p].decide(target_board, self.shots_by(p) + 1, self.last_result[p])
        result, ship = target_board.fire(d.cell)
        name = cell_name(*d.cell)
        self.last_result[p] = {"miss": f"{name} was a miss.",
                               "hit": f"{name} was a HIT on a ship.",
                               "sunk": f"{name} was a HIT and SANK the enemy {ship}."}[result]
        move = {"player": p, "cell": name, "result": result, "ship": ship, "reasoning": d.reasoning,
                "raw": d.raw, "valid_first_try": d.valid_first_try, "fallback": d.fallback,
                "latency": round(d.latency, 2), "attempts": d.attempts}
        self.moves.append(move)
        if target_board.all_sunk():
            self.winner = p
        else:
            self.current = 1 - p
        return move

    def stats(self, p: int) -> dict:
        mine = [m for m in self.moves if m["player"] == p]
        hits = sum(m["result"] != "miss" for m in mine)
        llm = [m for m in mine if m["latency"] > 0]
        return {
            "shots": len(mine),
            "hits": hits,
            "accuracy": hits / len(mine) if mine else 0.0,
            "sunk": sum(m["result"] == "sunk" for m in mine),
            "invalid": sum(not m["valid_first_try"] for m in mine),
            "fallback": sum(m["fallback"] for m in mine),
            "latency": sum(m["latency"] for m in llm) / len(llm) if llm else 0.0,
        }

    def to_dict(self) -> dict:
        return {"app": "prompt-battleship", "version": 1, "saved": datetime.now().isoformat(timespec="seconds"),
                "seed": self.seed, "mirror": self.mirror, "first": self.first, "fleets": self.fleets,
                "players": self.meta, "moves": self.moves, "winner": self.winner}


class ReplayPlayer:
    """Plays back the moves of a saved match, one by one."""
    kind = "replay"

    def __init__(self, moves):
        self.moves = iter(moves)

    def decide(self, board, turn, last_result):
        from agents import Decision
        m = next(self.moves)
        return Decision(parse_cell(m["cell"]), m["reasoning"], m.get("raw", ""), m["valid_first_try"],
                        m["fallback"], m["latency"], m.get("attempts", 1))


def match_from_replay(data: dict) -> Match:
    if data.get("app") != "prompt-battleship":
        raise ValueError("This file is not a Prompt Battleship replay.")
    players = [ReplayPlayer([m for m in data["moves"] if m["player"] == p]) for p in (0, 1)]
    return Match(players, data["players"], data["seed"], data["mirror"], data["first"], fleets=data["fleets"])


def report_markdown(m: Match) -> str:
    """A short match report to download."""
    lines = ["# Prompt Battleship match report", ""]
    for p in (0, 1):
        meta, s = m.meta[p], m.stats(p)
        lines += [f"## {meta['name']}: {meta['strategy']}" + ("  (winner)" if m.winner == p else ""),
                  f"- Model: {meta.get('model', '-')}",
                  f"- Shots: {s['shots']}, hits: {s['hits']}, accuracy: {s['accuracy']:.0%}, ships sunk: {s['sunk']}",
                  f"- Invalid first answers: {s['invalid']}, random fallbacks: {s['fallback']}",
                  f"- Average thinking time: {s['latency']:.1f} s", ""]
    lines += ["## Move log", "", "| # | Player | Cell | Result | Reasoning |", "|---|---|---|---|---|"]
    for i, mv in enumerate(m.moves, 1):
        why = mv["reasoning"].replace("\n", " ").replace("|", "/")[:200]
        lines.append(f"| {i} | {m.meta[mv['player']]['name']} | {mv['cell']} | {mv['result']} | {why} |")
    return "\n".join(lines) + "\n"
