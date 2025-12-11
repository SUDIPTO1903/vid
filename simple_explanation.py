# new_explainer.py
"""
This script reads transcript.txt and prints a very simple,
point-wise explanation of the content using OpenAI API.
"""

from openai import OpenAI
import os
from pathlib import Path

def get_simple_explanation(text, api_key):
    client = OpenAI(api_key=api_key)

    prompt = f"""
Explain the following transcript in VERY SIMPLE bullet points.
Keep points short, clear, and easy for a beginner.

Transcript:
{text}
"""

    resp = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=500
    )

    return resp.choices[0].message.content


def main():
    # 1) Read transcript
    transcript_file = Path("transcript.txt")

    if not transcript_file.exists():
        print("ERROR: transcript.txt not found. Run link_to_text.py first.")
        return

    transcript = transcript_file.read_text(encoding="utf-8")

    # 2) Read OpenAI API key
    api_key = os.getenv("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")
    if not api_key:
        api_key = input("Enter OpenAI API key (sk-...): ").strip()

    if not api_key:
        print("ERROR: API key missing.")
        return

    # 3) Generate explanation
    print("\nGenerating simple explanation...\n")
    explanation = get_simple_explanation(transcript, api_key)

    # 4) Print result
    print("\n--- SIMPLE EXPLANATION ---\n")
    print(explanation)
    print("\n---------------------------\n")

    # Optional: save it to a file
    Path("simple_explanation.txt").write_text(explanation, encoding="utf-8")
    print("Saved to simple_explanation.txt")

if __name__ == "__main__":
    main()
