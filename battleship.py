"""Battleship rules: fleets, shots, and the text views the AI players read."""
from __future__ import annotations

import random
from dataclasses import dataclass, field

SIZE = 8
ROWS = "ABCDEFGH"
FLEET = [("Battleship", 4), ("Cruiser", 3), ("Submarine", 3), ("Destroyer", 2)]


def cell_name(r: int, c: int) -> str:
    return f"{ROWS[r]}{c + 1}"


def parse_cell(text: str) -> tuple[int, int] | None:
    """'c5' -> (2, 4). Returns None when the text is not a cell on the board."""
    t = str(text).strip().upper().replace(" ", "")
    if len(t) < 2 or t[0] not in ROWS or not t[1:].isdigit():
        return None
    c = int(t[1:]) - 1
    return (ROWS.index(t[0]), c) if 0 <= c < SIZE else None


ALL_CELLS = [(r, c) for r in range(SIZE) for c in range(SIZE)]


@dataclass
class Ship:
    name: str
    cells: list[tuple[int, int]]
    hits: set = field(default_factory=set)

    @property
    def sunk(self) -> bool:
        return len(self.hits) == len(self.cells)


def random_fleet(rng: random.Random) -> list[dict]:
    """Place every ship in a straight line, with no overlaps and no touching ships."""
    while True:
        taken: set[tuple[int, int]] = set()
        fleet = []
        ok = True
        for name, length in FLEET:
            for _ in range(200):
                horiz = rng.random() < 0.5
                r = rng.randrange(SIZE if horiz else SIZE - length + 1)
                c = rng.randrange(SIZE - length + 1 if horiz else SIZE)
                cells = [(r, c + i) if horiz else (r + i, c) for i in range(length)]
                halo = {(a + dr, b + dc) for a, b in cells for dr in (-1, 0, 1) for dc in (-1, 0, 1)}
                if not halo & taken:
                    taken |= set(cells)
                    fleet.append({"name": name, "cells": [cell_name(a, b) for a, b in cells]})
                    break
            else:
                ok = False
                break
        if ok:
            return fleet


class Board:
    """One player's waters: their ships, and every shot the enemy has fired at them."""

    def __init__(self, fleet: list[dict]):
        self.fleet_spec = fleet
        self.ships = [Ship(s["name"], [parse_cell(x) for x in s["cells"]]) for s in fleet]
        self.shots: dict[tuple[int, int], str] = {}  # cell -> "miss" | "hit"

    def ship_at(self, cell):
        return next((s for s in self.ships if cell in s.cells), None)

    def fire(self, cell: tuple[int, int]) -> tuple[str, str | None]:
        """Returns ("miss" | "hit" | "sunk", ship name or None)."""
        if cell in self.shots:
            raise ValueError(f"{cell_name(*cell)} was already fired at")
        ship = self.ship_at(cell)
        if not ship:
            self.shots[cell] = "miss"
            return "miss", None
        ship.hits.add(cell)
        self.shots[cell] = "hit"
        return ("sunk" if ship.sunk else "hit"), ship.name

    def unfired(self) -> list[tuple[int, int]]:
        return [c for c in ALL_CELLS if c not in self.shots]

    def all_sunk(self) -> bool:
        return all(s.sunk for s in self.ships)

    def afloat(self) -> list[str]:
        return [f"{s.name} ({len(s.cells)})" for s in self.ships if not s.sunk]

    def symbol(self, cell) -> str:
        """What the enemy knows about one cell: . o X #"""
        res = self.shots.get(cell)
        if res is None:
            return "."
        if res == "miss":
            return "o"
        return "#" if self.ship_at(cell).sunk else "X"

    def enemy_view(self) -> str:
        """The grid as the attacker sees it, in plain text for the prompt."""
        lines = ["    " + " ".join(str(c + 1) for c in range(SIZE))]
        for r in range(SIZE):
            lines.append(f"{ROWS[r]}   " + " ".join(self.symbol((r, c)) for c in range(SIZE)))
        return "\n".join(lines)
