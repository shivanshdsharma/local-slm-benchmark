"""Pull all configured models. Run: python scripts/pull_models.py"""

import sys
sys.path.insert(0, ".")

from config.settings import get_settings
from src.slm_bench.ollama_client import OllamaManager
from src.slm_bench.logging_config import setup_logging


def main() -> None:
    cfg = get_settings()
    setup_logging(cfg.slm_log_level)
    mgr = OllamaManager(cfg.ollama_host)

    if not mgr.ping():
        print(f"ERROR: Cannot reach Ollama at {cfg.ollama_host}. Start it first.")
        sys.exit(1)

    for model in cfg.slm_models:
        mgr.ensure_model(model)

    print(f"\nAll {len(cfg.slm_models)} models ready.")


if __name__ == "__main__":
    main()