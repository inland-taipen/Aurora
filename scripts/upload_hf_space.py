"""
Upload app.py + requirements.txt to a Hugging Face Space (uses HF_TOKEN env).

  export HF_TOKEN=hf_...
  python scripts/upload_hf_space.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]

def main() -> None:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if not token:
        print("Set HF_TOKEN (write token): export HF_TOKEN=hf_...", file=sys.stderr)
        raise SystemExit(1)
    from huggingface_hub import HfApi

    repo = os.environ.get("HF_SPACE", "lokiii005/Aurora-demo")
    api = HfApi(token=token)
    for rel in ("app.py", "requirements.txt"):
        local = _ROOT / "space" / rel
        if not local.is_file():
            print("Missing", local, file=sys.stderr)
            raise SystemExit(1)
        api.upload_file(
            path_or_fileobj=str(local),
            path_in_repo=rel,
            repo_id=repo,
            repo_type="space",
        )
        print("Uploaded", rel, "->", repo)

    print("\n1) In Space Settings → Variables, set AURORA_MODEL = lokiii005/Aurora")
    print("2) App tab: https://huggingface.co/spaces/" + repo)


if __name__ == "__main__":
    main()
