# main.py
import subprocess
import sys

def run_script(script_name, *args):
    """Runs another Python script inside this project."""
    cmd = [sys.executable, script_name] + list(args)
    print(f"\n----- Running {script_name} -----\n")
    subprocess.run(cmd, check=True)
    print(f"\n----- Finished {script_name} -----\n")

def main():
    print("=== VidVibe Full Pipeline ===")
    print("1) YouTube → Audio")
    print("2) Audio → Text")
    print("3) Text → Chatbot\n")

    yt_link = input("Enter YouTube link: ").strip()

    # Step 1: Download audio
    run_script("yt_link_to_audio.py", yt_link)

    # Step 2: Convert audio to text
    run_script("link_to_text.py")

    # Step 3: Start chatbot
    run_script("text_to_bot.py")

    print("=== Pipeline complete! ===")

if __name__ == "__main__":
    main()
