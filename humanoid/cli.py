"""One lazy command entry point; help and task discovery do not import Genesis."""

import argparse
import importlib
import sys

COMMANDS = {
    name: f"scripts.{name}"
    for name in (
        "doctor",
        "train",
        "evaluate",
        "play",
        "export",
        "compare",
        "plot",
        "sweep",
        "validate_motion",
        "sim2sim",
        "transfer_plan",
        "transfer_summary",
        "task_smoke",
        "fidelity_audit",
        "recovery_study",
        "recovery_report",
        "response_study",
        "response_refine",
        "response_report",
        "response_integrity",
        "adaptive_recovery",
        "adaptive_report",
        "retained_recovery",
        "value_anchor_study",
    )
}
COMMANDS.update(
    {
        "diagnose": "scripts.diagnose_balance",
        "smoke": "scripts.smoke_extensions",
        "videos": "scripts.compare_videos",
        "assets": "scripts.assets",
    }
)


def main():
    """Dispatch to small commands, keeping their complete native --help output."""
    parser = argparse.ArgumentParser(prog="ghrl", description="Genesis Humanoid RL Benchmark")
    parser.add_argument("command", choices=["tasks", *COMMANDS], nargs="?")
    argv = sys.argv[1:]
    if argv and argv[0] in COMMANDS:
        sys.argv = [f"ghrl {argv[0]}", *argv[1:]]
        importlib.import_module(COMMANDS[argv[0]]).main()
        return
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
    elif args.command == "tasks":
        from humanoid.task_catalog import TASK_DEFINITIONS

        for key, (_, name, _) in TASK_DEFINITIONS.items():
            suffix = " [requires real NPZ; no trained tracker]" if key == "H5" else ""
            print(f"{key:4s}{name}{suffix}")
