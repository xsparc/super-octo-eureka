import random
import unittest

from tictactoe import LINES, Learner, Position


class GameTests(unittest.TestCase):
    def test_all_winning_lines_and_draw(self):
        for line in LINES:
            cells = [0] * 9
            for index in line:
                cells[index] = 1
            position = Position(tuple(cells), -1)
            self.assertEqual(position.winner, 1)
            self.assertTrue(position.terminal)
            self.assertEqual(position.actions, ())
        self.assertTrue(Position((1, -1, 1, 1, -1, -1, -1, 1, 1)).terminal)
        self.assertEqual(Position((1, -1, 1, 1, -1, -1, -1, 1, 1)).winner, 0)

    def test_move_is_immutable_and_illegal_moves_fail(self):
        initial = Position()
        next_position = initial.play(4)
        self.assertEqual(initial.cells, (0,) * 9)
        self.assertEqual(next_position.turn, -1)
        self.assertEqual(next_position.state[4], -1)
        for move in (-1, 9, True, 4):
            with self.assertRaises(ValueError):
                next_position.play(move)
        with self.assertRaises(ValueError):
            Position((1, 1, 1, -1, -1, 0, 0, 0, 0)).play(8)


class LearningTests(unittest.TestCase):
    def test_terminal_reward_and_opponent_value_sign(self):
        learner = Learner(alpha=1)
        winning = Position((1, 1, 0, -1, -1, 0, 0, 0, 0))
        learner.learn(winning, 2)
        self.assertEqual(learner.value(winning, 2), 1)
        previous = Position((1, 1, 0, -1, 0, 0, 0, 0, 0), -1)
        learner.learn(previous, 4)
        self.assertEqual(learner.value(previous, 4), -1)

    def test_values_persist_between_episodes(self):
        learner = Learner(seed=4)
        learner.train(100)
        before = dict(learner.values)
        learner.train(0)
        self.assertEqual(learner.values, before)
        learner.train(100)
        self.assertTrue(before.keys() <= learner.values.keys())
        self.assertNotEqual(before, learner.values)
        self.assertTrue(all(-1 <= value <= 1 for value in learner.values.values()))

    def test_seed_reproduces_training_and_evaluation_is_read_only(self):
        first, second = Learner(seed=8), Learner(seed=8)
        first.train(500)
        second.train(500)
        self.assertEqual(first.values, second.values)
        snapshot = dict(first.values)
        rng_state = first.rng.getstate()
        result = first.evaluate(50, seed=100)
        self.assertEqual(result, second.evaluate(50, seed=100))
        self.assertEqual(first.values, snapshot)
        self.assertEqual(first.rng.getstate(), rng_state)
        for counts in result.values():
            self.assertEqual(sum(counts.values()), 50)

    def test_policy_never_selects_an_occupied_cell(self):
        learner = Learner(seed=1)
        position = Position().play(4)
        learner.values[(position.state, 4)] = 100
        for _ in range(30):
            self.assertIn(learner.choose(position, random.Random(1)), position.actions)
        with self.assertRaises(ValueError):
            learner.choose(Position((1,) * 9), random.Random(1))

    def test_fixed_cohort_improves_over_untrained_policy_in_both_seats(self):
        learner = Learner(seed=7)
        before = learner.evaluate(300, seed=17)
        learner.train(20_000)
        after = learner.evaluate(300, seed=17)
        for side in ("as_x", "as_o"):
            self.assertLess(after[side]["losses"], before[side]["losses"])
            self.assertLess(after[side]["losses"], 30)

    def test_invalid_learning_parameters(self):
        for kwargs in ({"alpha": 0}, {"alpha": float("nan")}, {"epsilon": 2}):
            with self.assertRaises(ValueError):
                Learner(**kwargs)
        with self.assertRaises(ValueError):
            Learner().train(-1)
        with self.assertRaises(ValueError):
            Learner().evaluate(0, seed=0)


if __name__ == "__main__":
    unittest.main()
