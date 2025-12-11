import os
import subprocess
from pathlib import Path
import yt_dlp
import sys

URL = input("Enter YouTube link: ").strip()
FFMPEG_BIN = r"D:\ffmpeg-2025-12-07-git-c4d22f2d2c-full_build\bin"  # change if needed
FFMPEG_EXE = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
FFMPEG_PATH = str(Path(FFMPEG_BIN) / FFMPEG_EXE)

def list_formats(url):
    print("\n--- Listing formats ---")
    try:
        with yt_dlp.YoutubeDL({"quiet": True}) as ydl:
            info = ydl.extract_info(url, download=False)
    except Exception as e:
        print("Failed to list formats:", e)
        sys.exit(1)
    formats = info.get("formats", [])
    for f in formats:
        print(f"ID:{f.get('format_id')}\tEXT:{f.get('ext')}\tNOTE:{f.get('format_note')}\tVC:{f.get('vcodec')}\tAC:{f.get('acodec')}")
    return formats

def pick_audio(formats):
    audio_only = [f for f in formats if f.get("vcodec") == "none"]
    if not audio_only:
        # fallback: formats that include audio
        audio_only = [f for f in formats if f.get("acodec") not in (None, "none")]
    # prefer m4a/webm
    for ext in ("m4a","webm","opus","mp4"):
        for f in audio_only:
            if f.get("ext") == ext:
                return f["format_id"]
    if audio_only:
        return audio_only[0]["format_id"]
    return None

def download_format(url, fmt_id, out="temp_audio"):
    print(f"\nDownloading format id {fmt_id} ...")
    ydl_opts = {
        "format": str(fmt_id),
        "outtmpl": out + ".%(ext)s",
        "allow_unplayable_formats": True,
        "ffmpeg_location": FFMPEG_BIN,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
    except Exception as e:
        print("Download failed:", e)
        return None
    # find downloaded file
    for p in Path.cwd().glob(out + ".*"):
        size = p.stat().st_size
        print(f"Downloaded: {p}  size: {size} bytes")
        return str(p)
    print("No file found after download.")
    return None

def convert_with_ffmpeg(inp, out="yt_audio.wav"):
    if not Path(FFMPEG_PATH).exists():
        print("ffmpeg not found at:", FFMPEG_PATH)
        return False
    cmd = [FFMPEG_PATH, "-y", "-i", inp, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", out]
    print("\nRunning ffmpeg:", " ".join(cmd))
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    print("ffmpeg returncode:", proc.returncode)
    if proc.stderr:
        print("ffmpeg stderr:\n", proc.stderr)
    return proc.returncode == 0

def main():
    formats = list_formats(URL)
    chosen = pick_audio(formats)
    print("\nAuto-chosen format id:", chosen)
    if not chosen:
        print("No suitable format found. Run 'yt-dlp -F <url>' and pick a format id manually.")
        sys.exit(1)
    downloaded = download_format(URL, chosen)
    if not downloaded:
        print("Download returned no file. Try running the manual commands from the checklist (yt-dlp -F / cookies).")
        sys.exit(1)
    # if already wav, rename to yt_audio.wav
    p = Path(downloaded)
    if p.suffix.lower() == ".wav":
        p.rename("yt_audio.wav")
        print("Saved as yt_audio.wav")
        sys.exit(0)
    # else convert explicitly
    ok = convert_with_ffmpeg(downloaded, out="yt_audio.wav")
    if ok:
        print("\nConversion succeeded: yt_audio.wav")
    else:
        print("\nConversion failed. See ffmpeg stderr above.")

if __name__ == "__main__":
    main()
