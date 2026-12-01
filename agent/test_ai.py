"""AI key kaj kore kina check kore. Key print kore na."""
import sys
from ai_client import ask, AIError

try:
    reply = ask("Reply with exactly one short sentence: say that the AI connection works.")
    print("OK ->", reply.strip())
except AIError as exc:
    print("FAILED ->", exc)
    sys.exit(1)
