"""Materialize frozen V5 regression-baseline requests outside the source tree."""

from __future__ import annotations

import argparse
import tomllib
from pathlib import Path


def _path(base: Path, value: str) -> Path:
    return (base / value).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--input-root", type=Path, help="Location of the frozen input bundle")
    parser.add_argument("--bee-assets", type=Path, help="Location of the BEE weight bundle")
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = tomllib.loads(config_path.read_text())
    input_root = (args.input_root or _path(config_path.parent, config["input_root"])).resolve()
    bee_assets = (args.bee_assets or _path(config_path.parent, config["bee_assets"])).resolve()
    required = [
        "substrates.csv",
        "candidates.csv",
        "ground-truth-labels.csv",
        "rits-zero-shot-da-labels.csv",
        "rits-zero-shot-da-costs.csv",
    ]
    for seed in config["seeds"]:
        required.extend(
            (f"revealed-{seed:02d}.csv", f"pool-{seed:02d}.csv", f"attempted-{seed:02d}.csv")
        )
    missing = [name for name in required if not (input_root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Frozen baseline inputs missing: {missing}")

    template_root = config_path.parent / "baselines"
    trajectory_template = (template_root / "trajectory.toml.in").read_text()
    rendered: dict[Path, str] = {}
    for strategy in config["strategies"]:
        round_template = (template_root / f"{strategy}.toml.in").read_text()
        for seed in config["seeds"]:
            target = args.out_dir.resolve() / strategy / f"seed-{seed:02d}"
            round_path = target / "round.toml"
            substitutions = {
                "@INPUT_ROOT@": str(input_root),
                "@BEE_ASSETS@": str(bee_assets),
                "@SEED2@": f"{seed:02d}",
                "@SEED@": str(seed),
                "@ROUND_REQUEST@": str(round_path),
            }
            for path, template in (
                (round_path, round_template),
                (target / "trajectory.toml", trajectory_template),
            ):
                value = template
                for marker, replacement in substitutions.items():
                    value = value.replace(marker, replacement)
                if "@" in value:
                    raise ValueError(f"Unresolved request marker in {path}")
                tomllib.loads(value)
                rendered[path] = value

    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {args.out_dir}")
    for path, value in rendered.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value)
    print(f"Prepared {len(rendered) // 2} frozen baseline trajectories in {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
