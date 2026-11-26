"""Check Qwen model availability using YOUR authenticated Groq API key.

This only lists hosted models; it does NOT make a text-generation request.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = "qwen/qwen3.8-27b"


def main():
    load_dotenv(ROOT / ".env")
    token = os.getenv("GROQ_API_KEY", "").strip()
    if not token:
        raise SystemExit("GROQ_API_KEY missing. Create a .env file with your Groq API key.")

    from groq import Groq
    client = Groq(api_key=token, timeout=45.0, max_retries=0)
    try:
        result = client.models.list()
    except Exception as exc:
        status = getattr(exc, "status_code", None)
        print(f"Model-list check failed: {type(exc).__name__} (HTTP {status}).")
        print("Check your API key, connectivity and Groq account permissions.")
        return

    models = sorted({m.id for m in result.data})
    qwen_models = [name for name in models if "qwen" in name.lower()]
    chosen = os.getenv("GROQ_MODEL", DEFAULT_MODEL)
    print("GROQ MODEL AVAILABILITY (authenticated account)")
    print("Requested model:", chosen)
    print("Found in account model list:", "YES" if chosen in models else "NO")
    print("Accessible Qwen model IDs:")
    for name in qwen_models:
        print(" -", name)
    print("This command did not generate text or change billing/plan settings.")
    if chosen not in models:
        print("Update GROQ_MODEL in .env to one of the Qwen IDs above before live inference.")


if __name__ == "__main__":
    main()
