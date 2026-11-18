import getpass
import os
import subprocess
import sys
from pathlib import Path

script = Path("built_in_analytics.py")
if not script.is_file():
    raise SystemExit("Create built_in_analytics.py from R17 first.")
key = getpass.getpass("Authorized Gemini API key (hidden): ")
model = input("Available tool-capable model ID: ").strip()
if not key or not model:
    raise SystemExit("Missing setting; no call made.")
if input("Provider spending cap set? Type RUN for one attempt: ") != "RUN":
    raise SystemExit("Cancelled; no call made.")
child_env = dict(os.environ)
child_env.update(GEMINI_API_KEY=key, DOCPILOT_GEMINI_MODEL=model,
                 DOCPILOT_ANALYTICS_LIVE="1")
subprocess.run([sys.executable, str(script)], env=child_env, check=True)