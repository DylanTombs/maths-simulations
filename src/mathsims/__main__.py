"""Command line: list the simulations or render them to mp4.

python -m mathsims list
python -m mathsims render lorenz julia --out media
python -m mathsims render all
"""

import argparse
import sys
from pathlib import Path

from .registry import SIMULATIONS
from .render import save
from .style import apply_style


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="mathsims", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="show every simulation")
    render = sub.add_parser("render", help="render simulations to mp4")
    render.add_argument("names", nargs="+", help="simulation names, or 'all'")
    render.add_argument("--out", type=Path, default=Path("media"), help="output folder")
    render.add_argument("--fps", type=int, default=30)
    render.add_argument("--fast", action="store_true", help="tiny, quick renders for testing")
    return parser.parse_args(argv)


def resolve(names: list[str]) -> list[str]:
    if names == ["all"]:
        return list(SIMULATIONS)
    unknown = [n for n in names if n not in SIMULATIONS]
    if unknown:
        valid = ", ".join(SIMULATIONS)
        raise SystemExit(f"unknown simulation: {', '.join(unknown)}\nchoose from: {valid}, all")
    return names


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "list":
        width = max(map(len, SIMULATIONS))
        for sim in SIMULATIONS.values():
            print(f"{sim.name:<{width}}  {sim.description}")
        return 0
    try:
        names = resolve(args.names)
    except SystemExit as exc:
        print(exc, file=sys.stderr)
        return 2
    apply_style()
    for name in names:
        path = save(SIMULATIONS[name].build(args.fast), args.out / f"{name}.mp4", fps=args.fps)
        print(f"rendered {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
