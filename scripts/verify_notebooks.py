#!/usr/bin/env python3
"""Execute every code cell of all generated notebooks in order to verify zero errors and all asserts pass."""

import json
from pathlib import Path
import sys

NB_DIR = Path("/Users/huangdiyuan/Projects/llm-learning/notebooks")


def verify_notebook(nb_path: Path) -> None:
    print(f"\n{'=' * 80}\nVerifying {nb_path.name} ...\n{'=' * 80}")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    ns: dict = {"__name__": "__main__"}
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    for idx, cell in enumerate(code_cells):
        raw_lines = cell["source"]
        clean_lines = [
            line for line in raw_lines if not line.lstrip().startswith("!") and not line.lstrip().startswith("%")
        ]
        code_str = "".join(clean_lines)
        if not code_str.strip():
            continue
        try:
            exec(compile(code_str, f"{nb_path.name}#cell_{idx}", "exec"), ns)
        except Exception as e:
            print(f"❌ Error in {nb_path.name} code cell #{idx}:\n{code_str}\nException: {e}", file=sys.stderr)
            raise
    print(f"✅ {nb_path.name}: All {len(code_cells)} code cells executed and passed assertions!")


def main():
    notebooks = sorted(NB_DIR.glob("*.ipynb"))
    assert len(notebooks) == 6, f"Expected 6 notebooks, found {len(notebooks)}"
    for nb_path in notebooks:
        verify_notebook(nb_path)
    print("\n🎉 ALL 6 NOTEBOOKS VERIFIED SUCCESSFULLY WITH ZERO ERRORS!")


if __name__ == "__main__":
    main()
