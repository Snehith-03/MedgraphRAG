"""List Gemini model IDs available to your key (prints IDs only, never the key).
Run from repo root:  python scripts/list_gemini_models.py [filter-substring]
"""
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

env = {}
for line in Path(".env").read_text(encoding="utf-8").splitlines():
    if "=" in line and not line.startswith("#"):
        k, v = line.split("=", 1)
        env[k.strip()] = v.strip()

flt = sys.argv[1].lower() if len(sys.argv) > 1 else ""
req = urllib.request.Request(
    "https://generativelanguage.googleapis.com/v1beta/models?pageSize=200",
    headers={"x-goog-api-key": env["LLM_API_KEY"]},
)
try:
    data = json.load(urllib.request.urlopen(req, timeout=30))
except urllib.error.HTTPError as e:
    print("HTTP", e.code, e.read().decode()[:300].replace(env["LLM_API_KEY"], "<key>"))
    sys.exit(1)

for m in data.get("models", []):
    name = m["name"].removeprefix("models/")
    if flt in name.lower() and "generateContent" in m.get("supportedGenerationMethods", []):
        print(name, "|", m.get("displayName"))
