"""Package the shared Ravan AI simulation and renderer for browser play."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
STAGING = ROOT / "build" / "ravan_browser_game"
WEB_OUTPUT = ROOT / "site" / "game"
CORE_MODULES = (
    "__init__.py",
    "agent.py",
    "renderer.py",
    "risk.py",
    "route_rl.py",
    "simulation.py",
    "vehicle.py",
)


def main() -> None:
    if STAGING.exists():
        shutil.rmtree(STAGING)
    package_dir = STAGING / "src" / "ravan_game"
    package_dir.mkdir(parents=True)
    shutil.copy2(ROOT / "browser_game" / "main.py", STAGING / "main.py")
    shutil.copy2(ROOT / "src" / "__init__.py", STAGING / "src" / "__init__.py")
    for module in CORE_MODULES:
        shutil.copy2(ROOT / "src" / "ravan_game" / module, package_dir / module)

    command = [
        sys.executable,
        "-m",
        "pygbag",
        "--build",
        "--ume_block",
        "0",
        "--title",
        "Ravan AI Driving Game",
        "--app_name",
        "RavanAI",
        STAGING.as_posix(),
    ]
    subprocess.run(command, cwd=ROOT, check=True)

    built_web = STAGING / "build" / "web"
    if not (built_web / "index.html").is_file():
        raise FileNotFoundError(f"Pygbag did not produce {built_web / 'index.html'}")
    if WEB_OUTPUT.exists():
        shutil.rmtree(WEB_OUTPUT)
    shutil.copytree(built_web, WEB_OUTPUT)
    print(f"Browser game packaged at {WEB_OUTPUT}")


if __name__ == "__main__":
    main()
