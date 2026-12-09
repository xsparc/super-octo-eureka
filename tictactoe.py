"""Reproducible, dependency-free tabular self-play for the notebook experiment."""

import argparse
import json
import random
from dataclasses import dataclass

Board = tuple[int, ...]
LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))


@dataclass(frozen=True)
class Position:
    """An immutable board; X moves first and is represented by 1."""

    cells: Board = (0,) * 9
    turn: int = 1

    @property
    def winner(self) -> int:
        for a, b, c in LINES:
            if self.cells[a] and self.cells[a] == self.cells[b] == self.cells[c]:
                return self.cells[a]
        return 0

    @property
    def terminal(self) -> bool:
        return bool(self.winner) or 0 not in self.cells

    @property
    def actions(self) -> tuple[int, ...]:
        return () if self.terminal else tuple(i for i, cell in enumerate(self.cells) if not cell)

    @property
    def state(self) -> Board:
        """Express the state from the player-to-move's perspective."""
        return tuple(cell * self.turn for cell in self.cells)

    def play(self, action: int) -> "Position":
        if type(action) is not int or action not in self.actions:
            raise ValueError("move must select an empty cell in an unfinished game")
        cells = list(self.cells)
        cells[action] = self.turn
        return Position(tuple(cells), -self.turn)


class Learner:
    """A shared zero-sum Q table retained across independent self-play episodes."""

    def __init__(self, *, seed: int = 0, alpha: float = 0.3, epsilon: float = 0.2):
        if not 0 < alpha <= 1 or not 0 <= epsilon <= 1:
            raise ValueError("invalid learning or exploration rate")
        self.values: dict[tuple[Board, int], float] = {}
        self.rng = random.Random(seed)
        self.alpha = alpha
        self.epsilon = epsilon

    def value(self, position: Position, action: int) -> float:
        return self.values.get((position.state, action), 0.0)

    def choose(self, position: Position, rng: random.Random, *, explore: bool = False) -> int:
        actions = position.actions
        if not actions:
            raise ValueError("cannot choose a move in a finished game")
        if explore and rng.random() < self.epsilon:
            return rng.choice(actions)
        best = max(self.value(position, action) for action in actions)
        return rng.choice([action for action in actions if self.value(position, action) == best])

    def learn(self, position: Position, action: int) -> Position:
        successor = position.play(action)
        if successor.terminal:
            target = 1.0 if successor.winner == position.turn else 0.0
        else:
            # The successor is the opponent's turn, so its value changes sign.
            target = -max(self.value(successor, move) for move in successor.actions)
        previous = self.value(position, action)
        self.values[(position.state, action)] = previous + self.alpha * (target - previous)
        return successor

    def train(self, episodes: int) -> None:
        if type(episodes) is not int or episodes < 0:
            raise ValueError("episodes must be a nonnegative integer")
        for _ in range(episodes):
            position = Position()
            while not position.terminal:
                position = self.learn(position, self.choose(position, self.rng, explore=True))

    def evaluate(self, games: int, *, seed: int) -> dict[str, dict[str, int]]:
        """Evaluate both seats against random legal moves without updating training."""
        if type(games) is not int or games < 1:
            raise ValueError("games must be a positive integer")
        rng = random.Random(seed)
        results: dict[str, dict[str, int]] = {}
        for name, side in (("as_x", 1), ("as_o", -1)):
            counts = {"wins": 0, "draws": 0, "losses": 0}
            for _ in range(games):
                position = Position()
                while not position.terminal:
                    action = (
                        self.choose(position, rng)
                        if position.turn == side
                        else rng.choice(position.actions)
                    )
                    position = position.play(action)
                outcome = (
                    "draws"
                    if not position.winner
                    else ("wins" if position.winner == side else "losses")
                )
                counts[outcome] += 1
            results[name] = counts
        return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=20_000)
    parser.add_argument("--games", type=int, default=500, help="evaluation games in each seat")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if not 1 <= args.episodes <= 1_000_000 or not 1 <= args.games <= 10_000:
        parser.error("episodes must be 1..1000000 and games 1..10000")
    learner = Learner(seed=args.seed)
    learner.train(args.episodes)
    print(
        json.dumps(
            {
                "episodes": args.episodes,
                "evaluation_games_per_seat": args.games,
                "seed": args.seed,
                "learned_state_actions": len(learner.values),
                "opponent": "uniform_random_legal_moves",
                "results": learner.evaluate(args.games, seed=args.seed + 1),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
