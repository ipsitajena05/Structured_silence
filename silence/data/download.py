"""Fetch ACI-Bench and MTS-Dialog at the commits pinned in configs/data.yaml.

python -m silence.data.download
"""

import subprocess

import yaml

from silence.common.paths import CONFIGS, DATA

EXTERNAL = DATA / "external"


def main() -> None:
    sources = yaml.safe_load((CONFIGS / "data.yaml").read_text(encoding="utf-8"))["sources"]
    for name, cfg in sources.items():
        if "repo" not in cfg:
            continue
        dest = EXTERNAL / name
        if not dest.exists():
            subprocess.run(["git", "clone", "--quiet", cfg["repo"], str(dest)], check=True)
        subprocess.run(["git", "-C", str(dest), "checkout", "-q", cfg["commit"]], check=True)
        print(f"{name}: {cfg['commit'][:7]} in {dest}")


if __name__ == "__main__":
    main()
