"""Step 3c: apply the hand-reviewed names in label_fixes.json to topic_info.json (keeps the LLM draft as llm_label)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import TOPIC_INFO  # noqa: E402

fixes = json.loads((Path(__file__).parent / "label_fixes.json").read_text())
info = json.loads(TOPIC_INFO.read_text())
changed = 0
for t in info["topics"]:
    new = fixes["topics"].get(str(t["topic"]))
    if new:
        t.setdefault("llm_label", t["label"])
        changed += new != t["llm_label"]
        t["label"] = new
for a in info.get("areas", []):
    new = fixes["areas"].get(str(a["area"]))
    if new:
        a.setdefault("llm_label", a["label"])
        a["label"] = new
TOPIC_INFO.write_text(json.dumps(info, indent=1))
print(f"applied: {changed} of {len(info['topics'])} topic names changed from the LLM draft")
