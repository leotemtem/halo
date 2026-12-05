"""Wrapper entrypoint that registers `alert_triage` and checks the recipe's dataset against the pinned pool before
launching Halo's environmental GRPO trainer.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import halo_env  # noqa: F401,E402  # registers environment_type: alert_triage
import yaml  # noqa: E402
from build_triage_data import verify_pool_dataset  # noqa: E402

from halo.entrypoints.script import with_distributed_teardown  # noqa: E402
from scripts.training.grpo.environmental import main  # noqa: E402

if __name__ == "__main__":
    recipe = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
    sys.stderr.write(json.dumps({"rollout_dataset": verify_pool_dataset(Path(recipe["dataset"]))}) + "\n")
    with_distributed_teardown(main)()
