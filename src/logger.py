"""
Simple file logger — writes tool and RAG calls to logs/agent.log.
Cleared at the start of every run.
"""

import os
from datetime import datetime

LOG_PATH = "logs/agent.log"


def init_log():
    """Clear the log file at the start of every run."""
    os.makedirs("logs", exist_ok=True)
    with open(LOG_PATH, "w") as f:
        f.write(f"=== Agent Run: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ===\n\n")


def log(message: str):
    """Append a line to the log file."""
    timestamp = datetime.now().strftime("%H:%M:%S")
    with open(LOG_PATH, "a") as f:
        f.write(f"[{timestamp}] {message}\n")