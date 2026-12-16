import argparse
import os
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

TARGET_FILE = Path("buggy_math.py")
BACKUP_FILE = Path("buggy_math_broken.py")
MAX_ATTEMPTS = 3
MODEL_NAME = "gemini-4-hydrogen"


class FixProposal(BaseModel):
    """Structured JSON response expected from Gemini for each fix attempt."""

    explanation: str = Field(
        description="Concise 2-line explanation of what caused the bug and how it was fixed."
    )
    fixed_code: str = Field(
        description="Complete valid Python source code for buggy_math.py without markdown fences."
    )


def run_tests() -> tuple[bool, str]:
    """Run pytest in the active Python environment and return (passed, output)."""
    result = subprocess.run(
        [sys.executable, "-m", "pytest"],
        capture_output=True,
        text=True,
    )
    output = (result.stdout + "\n" + result.stderr).strip()
    return result.returncode == 0, output


def reset_demo() -> None:
    """Restore buggy_math.py from the clean broken reference copy."""
    if not BACKUP_FILE.exists():
        print(f"Cannot reset: {BACKUP_FILE} was not found.")
        sys.exit(1)

    TARGET_FILE.write_text(BACKUP_FILE.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"Reset {TARGET_FILE} from {BACKUP_FILE}. Ready to run the demo again.")


def build_prompt(
    current_code: str,
    error_output: str,
    previous_attempts: list[dict[str, str]],
) -> str:
    """Build a prompt with the broken code, test failure, and prior failed attempts."""
    history_section = ""
    if previous_attempts:
        history_blocks = []
        for idx, attempt in enumerate(previous_attempts, start=1):
            history_blocks.append(
                f"Attempt {idx} explanation: {attempt['explanation']}\n"
                f"Attempt {idx} code:\n{attempt['fixed_code']}\n"
                f"Attempt {idx} pytest output:\n{attempt['error']}"
            )
        history_section = (
            "\n--- Previous Failed Attempts (do not repeat these mistakes) ---\n"
            + "\n\n".join(history_blocks)
            + "\n"
        )

    return f"""You are an autonomous Python debugging assistant.
Fix the bug in {TARGET_FILE.name} so all pytest tests pass.
Return valid JSON matching the requested schema:
- explanation: a concise 2-line explanation of the bug and fix
- fixed_code: the complete Python file contents with no markdown backticks

--- Current {TARGET_FILE.name} ---
{current_code}

--- Latest pytest error output ---
{error_output}
{history_section}"""


def request_fix(client: genai.Client, prompt: str) -> FixProposal:
    """Call Gemini's Interactions API and parse the structured FixProposal response."""
    interaction = client.interactions.create(
        model=MODEL_NAME,
        input=prompt,
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": FixProposal.model_json_schema(),
        },
    )
    return FixProposal.model_validate_json(interaction.output_text)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Autonomous CI/CD Failure Healer (Step 2 prototype)"
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Restore buggy_math.py to its original broken state from buggy_math_broken.py.",
    )
    args = parser.parse_args()

    if args.reset:
        reset_demo()
        return

    # 1. Load GEMINI_API_KEY from .env before running the healing loop.
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")

    # 2. Back up the original file in memory so we can roll back if all attempts fail.
    original_code = TARGET_FILE.read_text(encoding="utf-8")
    current_code = original_code

    # 3. Run pytest first; stop early if everything already passes.
    print("Running initial pytest check...")
    passed, test_output = run_tests()
    if passed:
        print("\n=== Success ===")
        print("All tests already pass! No healing needed.")
        print(test_output)
        return

    print("\n--- Initial Test Failure Detected ---")
    print(test_output)

    if not api_key or api_key == "your_key_here":
        print(
            "\nMissing GEMINI_API_KEY. Copy .env.example to .env and add your real API key."
        )
        sys.exit(1)

    # 4. Initialize the Gemini client (limit retries to 2 attempts to fail fast on 503s).
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(attempts=2)
        ),
    )

    previous_attempts: list[dict[str, str]] = []

    # 5. Try up to MAX_ATTEMPTS times to propose, apply, and verify a fix.
    for attempt in range(1, MAX_ATTEMPTS + 1):
        print(f"\n=== Healing Attempt {attempt}/{MAX_ATTEMPTS} ===")
        prompt = build_prompt(current_code, test_output, previous_attempts)

        try:
            proposal = request_fix(client, prompt)
        except Exception as exc:
            print(f"Gemini request or JSON parsing failed: {exc}")
            previous_attempts.append(
                {
                    "explanation": "API or schema validation error",
                    "fixed_code": current_code,
                    "error": str(exc),
                }
            )
            continue

        print("Explanation:")
        print(proposal.explanation)

        # Write the proposed fix to buggy_math.py and re-run pytest to verify.
        TARGET_FILE.write_text(proposal.fixed_code.rstrip() + "\n", encoding="utf-8")
        current_code = TARGET_FILE.read_text(encoding="utf-8")

        print(f"\nRe-running pytest after attempt {attempt}...")
        passed, test_output = run_tests()
        if passed:
            print(f"\n=== Healing Succeeded on Attempt {attempt}/{MAX_ATTEMPTS} ===")
            print(test_output)
            return

        print(f"Attempt {attempt} did not pass all tests:")
        print(test_output)
        previous_attempts.append(
            {
                "explanation": proposal.explanation,
                "fixed_code": current_code,
                "error": test_output,
            }
        )

    # 6. All attempts failed: roll back to the original backup and escalate cleanly.
    TARGET_FILE.write_text(original_code, encoding="utf-8")
    print(
        f"\n=== Escalation Required ===\n"
        f"All {MAX_ATTEMPTS} auto-healing attempts failed. "
        f"Restored original {TARGET_FILE} from in-memory backup."
    )
    sys.exit(1)


if __name__ == "__main__":
    main()
