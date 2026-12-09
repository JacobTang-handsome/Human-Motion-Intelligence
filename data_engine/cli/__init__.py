"""Command-line entry points for the Data Engine."""
import argparse
import json
from pathlib import Path

from data_engine.config import load_and_run
from data_engine.examples.demo import create_inputs
from data_engine.schemas import export_schemas
from data_engine.storage import DatasetStore, verify

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo")
    demo.add_argument("output", type=Path)
    demo.add_argument("--parquet", action="store_true")
    ingest = commands.add_parser("ingest")
    ingest.add_argument("config", type=Path)
    ingest.add_argument("output", type=Path)
    ingest.add_argument("--parquet", action="store_true")
    check = commands.add_parser("verify")
    check.add_argument("dataset", type=Path)
    schemas = commands.add_parser("schemas")
    schemas.add_argument("output", type=Path)
    delete = commands.add_parser("delete-session")
    delete.add_argument("store", type=Path)
    delete.add_argument("session_id")
    delete.add_argument("--yes", action="store_true", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
            config = create_inputs(args.output/"inputs")
            dataset = load_and_run(config, args.output/"datasets", parquet=args.parquet)
            print(dataset)
        elif args.command == "ingest":
            print(load_and_run(args.config, args.output, parquet=args.parquet))
        elif args.command == "verify":
            print(json.dumps(verify(args.dataset), indent=2))
        elif args.command == "schemas":
            export_schemas(args.output)
        elif args.command == "delete-session":
            DatasetStore(args.store).delete(args.session_id)
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        parser.exit(2, f"hme: {exc}\n")
    return 0
