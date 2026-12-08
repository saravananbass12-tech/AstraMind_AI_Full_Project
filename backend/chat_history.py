import json
import re
from datetime import datetime
from pathlib import Path

from backend.config import HISTORY_DIR


def save_chat(messages, name="chat"):
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)

    safe = re.sub(
        r"[^A-Za-z0-9_-]+",
        "_",
        name
    ).strip("_") or "chat"

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{timestamp}_{safe}.json"

    path = HISTORY_DIR / filename

    path.write_text(
        json.dumps(messages, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    return filename


def list_chats():
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)

    return sorted(
        [p.name for p in HISTORY_DIR.glob("*.json")],
        reverse=True
    )


def load_chat(filename):
    # Prevent loading files outside the history directory
    safe_name = Path(filename).name

    if safe_name != filename or not safe_name.endswith(".json"):
        raise ValueError("Invalid chat history filename.")

    path = HISTORY_DIR / safe_name

    if not path.exists():
        raise FileNotFoundError("Chat history not found.")

    return json.loads(
        path.read_text(encoding="utf-8")
    )