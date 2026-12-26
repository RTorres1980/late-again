"""Check WANDB_API_KEY before a long run. Says what is wrong with it without ever printing it."""

import os
import re
import sys


def problem(key: str) -> str | None:
    if re.search(r"https?://|wandb\.ai|coreweave", key):
        return "it looks like a web address, not a key"
    if re.search(r"\s", key):
        return "it has spaces or line breaks in the middle"
    if re.search(r"[^A-Za-z0-9_]", key):
        return "it has punctuation in it; a key is only letters, digits and underscores"
    if len(key) < 40:
        return "it is too short to be a full key"
    return None


def main():
    raw = os.environ.get("WANDB_API_KEY", "")
    key = raw.strip().strip("\"'").strip()
    if not key:
        print("No WANDB_API_KEY set. The run will not be logged to Weights & Biases.")
        return
    why = problem(key)
    if why:
        sys.exit(f"WANDB_API_KEY can't be used: {why}.")
    os.environ["WANDB_API_KEY"] = key
    import wandb
    try:
        wandb.login(key=key, verify=True)
    except Exception as e:
        sys.exit(f"Weights & Biases did not accept the key ({type(e).__name__}).")
    print("Weights & Biases accepted the key.")
    if os.environ.get("GITHUB_ENV"):
        print(f"::add-mask::{key}")
        with open(os.environ["GITHUB_ENV"], "a") as f:
            f.write(f"WANDB_API_KEY={key}\n")


if __name__ == "__main__":
    main()
