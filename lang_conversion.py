# convert_transcript_language.py
"""
Convert transcript.txt into Hindi or Bengali using OpenAI.
"""

from openai import OpenAI
from pathlib import Path
import os

def translate_text(text, language, api_key):
    client = OpenAI(api_key=api_key)

    if language.lower() == "hindi":
        instruction = "Translate the following text into very clear and simple Hindi."
    elif language.lower() in ("bengali", "bangla", "beng"):
        instruction = "Translate the following text into very clear and simple Bengali."
    else:
        raise ValueError("Unsupported language. Use 'Hindi' or 'Bengali'.")

    prompt = f"{instruction}\n\nText:\n{text}"

    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=1200
    )

    return response.choices[0].message.content


def main():
    transcript_path = Path("transcript.txt")

    if not transcript_path.exists():
        print("ERROR: transcript.txt not found. Run the transcription step first.")
        return

    transcript = transcript_path.read_text(encoding="utf-8")

    # API key
    api_key = os.getenv("OPENAI_API_KEY") or input("Enter OpenAI API key: ").strip()
    if not api_key:
        print("ERROR: No API key provided.")
        return

    # Choose language
    lang = input("Convert to which language? (Hindi / Bengali): ").strip().lower()

    print("\nTranslating... please wait...\n")

    try:
        translated = translate_text(transcript, lang, api_key)
    except Exception as e:
        print("ERROR during translation:", e)
        return

    # Save output file
    out_file = f"transcript_{lang}.txt"
    Path(out_file).write_text(translated, encoding="utf-8")

    print(f"Translation completed!\nSaved as: {out_file}\n")
    print("---- TRANSLATED TEXT PREVIEW ----\n")
    print(translated[:800])  # preview first 800 chars


if __name__ == "__main__":
    main()
