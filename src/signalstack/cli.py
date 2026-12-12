from __future__ import annotations

import argparse
import json
import logging
import sys

from signalstack.config import load_config, resolve_project_path
from signalstack.data.cache import load_market_data
from signalstack.logging_config import configure_logging
from signalstack.pipeline import download_market_data, generate_latest_signals, run_backtest

logger = logging.getLogger(__name__)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="signalstack", description="Walk-forward multi-signal quantitative equity research system")
    parser.add_argument("--config", default="configs/default.yaml", help="YAML configuration file")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("download", help="Download and cache adjusted OHLCV data")
    backtest_parser = subparsers.add_parser("backtest", help="Run the full walk-forward backtest")
    backtest_parser.add_argument("--refresh-data", action="store_true", help="Download fresh data before running")
    signals_parser = subparsers.add_parser("signals", help="Generate latest next-session target weights")
    signals_parser.add_argument("--refresh-data", action="store_true", help="Download fresh data before generating signals")
    validate_parser = subparsers.add_parser("validate", help="Validate config, universe, and cached data")
    validate_parser.add_argument("--verify-hashes", action="store_true", help="Recompute and verify cache checksums")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    configure_logging(args.log_level)
    try:
        config, project_root = load_config(args.config)
        if args.command == "download":
            data = download_market_data(config, project_root)
            logger.info("Downloaded %d sessions for %d tickers", len(data.dates), len(data.tickers))
        elif args.command == "backtest":
            result, _, report_dir = run_backtest(config, project_root, refresh_data=args.refresh_data)
            print(json.dumps(result.metrics, indent=2, allow_nan=True))
            print(f"Reports: {report_dir}")
        elif args.command == "signals":
            output = generate_latest_signals(config, project_root, refresh_data=args.refresh_data)
            print(f"Latest signal file: {output}")
        elif args.command == "validate":
            from signalstack.pipeline import load_universe
            universe = load_universe(config, project_root)
            cache_dir = resolve_project_path(project_root, config.data.cache_dir)
            data = load_market_data(cache_dir, verify_hashes=args.verify_hashes)
            missing = sorted(set(universe.tickers + [config.data.benchmark.upper()]).difference(data.tickers))
            if missing:
                raise ValueError(f"Cached data is missing configured tickers: {missing}")
            print(f"Config valid | Universe: {len(universe.tickers)} tickers | Data: {len(data.dates)} sessions")
        return 0
    except Exception as exc:
        logger.exception("Command failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
