# Reproducible self-play

Baseline: `9ffa232d1fca61d0eaa669f03dbda3ea85d558a8`, reviewed 2026-12-09.
No CI or tests existed. The CPU notebook initialized learned values from
scratch inside each game and referenced the global `env` inside instances.
The GPU section was incomplete. This foundation repair precedes acceleration.

The standalone module separates immutable game transitions, persistent tabular
learning and read-only evaluation. It removes NumPy/GPU installation from the
core experiment. It deliberately uses a documented zero-sum Q-learning update,
not the notebook's broken state-value lifecycle. No saved model format changes.

The retained-value approach follows the educational use of tic-tac-toe value
learning in [Sutton and Barto, chapter 1](https://www.andrew.cmu.edu/course/10-703/textbook/BartoSutton.pdf).
This is an original implementation; it does not reproduce their exact policy.
Separate RNGs follow [Python's reproducibility guidance](https://docs.python.org/3/library/random.html#notes-on-reproducibility).

## Acceptance

Learning survives subsequent episodes; each game starts empty. Moves cannot
overwrite a cell or extend a finished game. Opponent values change sign in the
backup. Evaluation leaves both Q values and training RNG unchanged. The fixed
training cohort improves random-opponent performance in both seats. Invalid
CLI limits fail before training. README reports the opponent and limits.

Observed locally on Windows/Python 3.14.5, 2026-12-09:

- `python -m unittest discover -s tests -v`: 10 passed. Tests cover all eight winning lines, draws, invalid moves, terminal reward,
  opponent sign, retained state, deterministic seeds and evaluation passed.
- `ruff check .`, `ruff format --check .`, and `ty check`: passed.
- `python tictactoe.py --episodes 20000 --games 500 --seed 7`: completed;
  13,682 learned state-actions; X 481/19/0 and O 398/100/2 wins/draws/losses.
- `python tools/check_governance.py` and its dated `--strict` invocation: passed.

No GPU acceleration, adversarial-opponent optimality or cross-version identical
random sequences are claimed. Independent review remains pending. Next useful
work is evaluation against a minimax opponent and a versioned model save/load
contract, after review of this functioning baseline.
