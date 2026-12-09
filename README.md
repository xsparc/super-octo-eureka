# Tic-tac-toe self-play

A small, reproducible reinforcement-learning experiment derived from
`TTT_RL.ipynb`. The supported headless path needs Python 3.11+ and no third-party
runtime packages:

```sh
python tictactoe.py --episodes 20000 --games 500 --seed 7
```

The learner retains its Q table across games, starts each episode with a fresh
immutable board, and evaluates both X and O against uniform random legal moves.
Evaluation neither updates the table nor consumes the training RNG. The JSON
report identifies training episodes, evaluation count, seed and opponent.

The notebook is preserved as a historical CPU/GPU exploration. Its original
training path resets value estimates per game and uses a global environment;
use `tictactoe.py` for repeatable training. The unfinished GPU cells are not a
supported training implementation.

## Learning rule

States are represented from the player-to-move's perspective. Epsilon-greedy
self-play explores with probability 0.2; otherwise it selects the largest Q
value, breaking ties with a seeded RNG. The update is
`Q(s,a) += 0.3 * (target - Q(s,a))`. A winning move targets 1, a draw targets 0,
and a nonterminal move targets the negative of the opponent's best successor
value. The finite game uses an undiscounted return. Only legal moves are selected.

Windows/Python 3.14.5, seed 7, 20,000 training games and 500 evaluation games
per seat produced 481 wins / 19 draws / 0 losses as X and 398 / 100 / 2 as O.
These results are against a random opponent, not proof of optimal play.
Exact seeded output is scoped to the interpreter and algorithm version.

## Development

```sh
python -m unittest discover -s tests -v
ruff check .
ruff format --check .
ty check
python tools/check_governance.py --as-of 2026-12-09 --strict
```

CI pins Ruff 0.17.3 and ty 1.3.0 and runs on Windows/Linux with Python 3.11/3.14.
The historical notebook is excluded from linting; it is not executed in CI.
Tests verify the update target and opponent sign, legal moves, persistent values,
fresh episodes, deterministic seeds, and read-only evaluation. A fixed cohort
must improve over an untrained random-tie policy in both seats.

[Design and verification](docs/governance/self-play.md) · [MIT license](LICENSE)
