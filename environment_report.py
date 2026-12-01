"""Run in the analysis environment to record actual package versions."""
import importlib
import platform
from pathlib import Path

packages = ["numpy", "pandas", "scipy", "statsmodels", "sklearn", "matplotlib", "openpyxl"]
lines = ["Python: " + platform.python_version(), "Platform: " + platform.platform()]
for name in packages:
    module = importlib.import_module(name)
    lines.append(name + ": " + module.__version__)
Path("environment.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
