"""Check the local OpenSteward evidence map and its review date."""

import argparse
import json
from datetime import date
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", type=date.fromisoformat, default=date.today())
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        data = json.loads((root / "docs/governance/project-evidence.json").read_text("utf-8"))
        if data["project"] != "super-octo-eureka" or data["schema_version"] != 1:
            raise ValueError("identity")
        reviewed, due = (date.fromisoformat(data[key]) for key in ("last_reviewed", "review_due"))
        if reviewed > due or (args.strict and due < args.as_of):
            raise ValueError("review date")
        if data["authority"] != "README.md" or not data["approval_ref"].startswith("conversation:"):
            raise ValueError("authority")
        for field in ("implementation_refs", "verification_refs", "design_refs"):
            if not isinstance(data[field], list) or not data[field]:
                raise ValueError("references")
            for ref in data[field]:
                path = (root / ref).resolve()
                if Path(ref).is_absolute() or not path.is_relative_to(root) or not path.is_file():
                    raise ValueError("reference")
    except (OSError, ValueError, KeyError, TypeError):
        print("governance: invalid or overdue evidence")
        return 1
    print("governance: passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
