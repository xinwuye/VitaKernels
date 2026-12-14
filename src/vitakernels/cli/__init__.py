#!/usr/bin/env python3
"""Run VitaKernels from a source checkout, without a global PYTHONPATH."""

import argparse
import os
from pathlib import Path
import runpy
import shutil
import sys

PACKAGE = Path(__file__).resolve().parents[1]
ASSETS = PACKAGE / "_assets"
ROOT = ASSETS if ASSETS.is_dir() else PACKAGE.parents[1]

COMMANDS = {
    "prepare": "prepare_local_cases",
    "verify": "verify_case_packs",
    "workspace": "materialize_agent_workspace",
    "evaluate": "evaluate_candidate",
    "freeze": "finalize_candidate",
}


def main():
    sys.dont_write_bytecode = True
    if sys.argv[1:2] == ["init"]:
        parser = argparse.ArgumentParser(description="Create a writable evaluator from a wheel.")
        parser.add_argument("destination", type=Path)
        dest = parser.parse_args(sys.argv[2:]).destination.resolve()
        if not ASSETS.is_dir():
            parser.error("Editable installations already have a writable checkout.")
        if dest.is_relative_to(PACKAGE):
            parser.error("Choose a directory outside the installed package.")
        ignore = shutil.ignore_patterns("_assets", "__pycache__", "*.pyc", "upstream")
        shutil.copytree(ASSETS, dest, ignore=ignore)
        shutil.copytree(PACKAGE, dest / "src" / "vitakernels", ignore=ignore)
        print(f"Run: python {dest / 'scripts/vk.py'} --help")
        return
    if ASSETS.is_dir() and sys.argv[1:2] not in ([], ["-h"], ["--help"], ["list"]):
        raise SystemExit("Run 'vitakernels init DIR' once, then 'python DIR/scripts/vk.py ...'.")
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "third_party/rfdiffusion_se3_transformer")]
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     epilog="Wheel installations: vitakernels init DIR")
    parser.add_argument("command", choices=["list", "community", *COMMANDS])
    if sys.argv[1:2] == ["community"]:
        script = ROOT / "scripts" / "prepare_level2_community.py"
        sys.argv = [str(script), *sys.argv[2:]]
        runpy.run_path(str(script), run_name="__main__")
        return
    if sys.argv[1:2] and sys.argv[1] in COMMANDS and "--help" in sys.argv[2:]:
        script = ROOT / "scripts" / (COMMANDS[sys.argv[1]] + ".py")
        sys.argv = [str(script), "--help"]
        runpy.run_path(str(script), run_name="__main__")
        return
    parser.add_argument("--suite", choices=("level1", "level2"), required=True)
    args, rest = parser.parse_known_args()
    os.environ["VITAKERNELS_SUITE"] = args.suite
    if args.command == "list":
        if rest:
            parser.error(f"unknown arguments: {rest}")
        from vitakernels.evaluation.suite import discover_suite_tasks, get_suite_definition

        for name in discover_suite_tasks(get_suite_definition(args.suite, ROOT)):
            print(name)
        return
    script = ROOT / "scripts" / (COMMANDS[args.command] + ".py")
    sys.argv = [str(script), "--suite", args.suite, *rest]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
