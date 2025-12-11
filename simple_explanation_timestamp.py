# simple_explanation_with_timestamps.py
"""
Generates:
1) Simple bullet-point explanation
2) Timestamp-wise explanation (AI-estimated) 
from transcript.txt using OpenAI.
"""

from openai import OpenAI
from pathlib import Path
import os


# -------------------- SIMPLE EXPLANATION --------------------
def get_simple_explanation(text, client):
    prompt = f"""
Explain the following transcript in **very simple, short bullet points** 
so even a beginner can understand.

Transcript:
{text}

Write ONLY bullet points. No paragraph.
"""

    resp = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=700
    )
    return resp.choices[0].message.content


# -------------------- TIMESTAMP-WISE EXPLANATION --------------------
def get_timestamp_explanation(text, client):
    prompt = f"""
Create a **timestamp-wise explanation** of this transcript.

Since real timestamps are missing, please:
- Divide the transcript into logical sections
- Assign approximate timestamps like 0:00–0:20, 0:20–0:45, etc.
- Each section should have a short clear explanation

Transcript:
{text}

Write output like:

0:00–0:20 → Intro about topic
0:20–0:45 → Explains definition
0:45–1:30 → Gives examples
...
"""

    resp = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=900
    )
    return resp.choices[0].message.content



# -------------------- MAIN PIPELINE --------------------
def main():
    transcript_file = Path("transcript.txt")

    if not transcript_file.exists():
        print("ERROR: transcript.txt not found. Run transcription first.")
        return

    transcript = transcript_file.read_text(encoding="utf-8")

    api_key = os.getenv("OPENAI_API_KEY") or input("Enter OpenAI API key: ").strip()
    if not api_key:
        print("ERROR: API key missing.")
        return

    client = OpenAI(api_key=api_key)

    print("\nGenerating simple explanation...\n")
    simple_exp = get_simple_explanation(transcript, client)
    Path("simple_explanation.txt").write_text(simple_exp, encoding="utf-8")
    print("✓ simple_explanation.txt created!")

    print("\nGenerating timestamp-wise explanation...\n")
    time_exp = get_timestamp_explanation(transcript, client)
    Path("timestamp_explanation.txt").write_text(time_exp, encoding="utf-8")
    print("✓ timestamp_explanation.txt created!")

    print("\n--- PREVIEW (simple explanation) ---\n")
    print(simple_exp[:600], "\n")

    print("\n--- PREVIEW (timestamp-wise explanation) ---\n")
    print(time_exp[:600], "\n")

    print("DONE! All files generated successfully.\n")


if __name__ == "__main__":
    main()
