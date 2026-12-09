import json
import subprocess
import sys
import unittest
from pathlib import Path


class CliTests(unittest.TestCase):
    def invoke(self, *arguments):
        return subprocess.run(
            [sys.executable, str(Path(__file__).resolve().parents[1] / "tictactoe.py"), *arguments],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )

    def test_installed_python_entry_point_has_repeatable_report(self):
        arguments = ("--episodes", "100", "--games", "20", "--seed", "5")
        first = self.invoke(*arguments)
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(first.stdout, self.invoke(*arguments).stdout)
        report = json.loads(first.stdout)
        self.assertEqual(report["opponent"], "uniform_random_legal_moves")
        self.assertGreater(report["learned_state_actions"], 0)
        for counts in report["results"].values():
            self.assertEqual(sum(counts.values()), 20)

    def test_invalid_bounds_produce_no_result(self):
        for arguments in (("--episodes", "0"), ("--games", "10001"), ("--episodes", "x")):
            result = self.invoke(*arguments)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
