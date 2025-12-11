import re
import yt_dlp
from pathlib import Path

ANSI_RE = re.compile(r'\x1B\[[0-?]*[ -/]*[@-~]')  # remove ANSI escape sequences

def _find_temp_file(tmp_prefix="tmp_audio"):
    """Return the first matching file like tmp_audio.* or None."""
    for p in Path.cwd().glob(f"{tmp_prefix}.*"):
        return str(p)
    return None

def download_audio(url, tmp_prefix="tmp_audio", max_attempts=3, verbose_logger=None):
    """
    Robust download_audio wrapper that tries multiple yt-dlp format strategies.
    Returns downloaded filepath (first successful), otherwise raises RuntimeError
    with helpful debug messages.
    - verbose_logger: optional function(msg) to receive debug strings (e.g., append_log)
    """
    def log(msg):
        if verbose_logger:
            verbose_logger(msg)

    # candidate format strings to try (in order)
    format_candidates = [
        "bestaudio[ext=m4a]/bestaudio/best",   # prefer m4a (most compatible)
        "bestaudio/best",                      # generic best audio
        "bestaudio[protocol^=m3u8]/bestaudio/best",  # try m3u8 (SABR/hls)
        "bestaudio[ext=webm]/bestaudio/best"
    ]

    errors = []
    # Try each candidate format (up to max_attempts different runs)
    for fmt in format_candidates[:max_attempts]:
        # clear any previous temp files
        for p in Path.cwd().glob(f"{tmp_prefix}.*"):
            try:
                Path(p).unlink()
            except Exception:
                pass

        ydl_opts = {
            "format": fmt,
            "outtmpl": f"{tmp_prefix}.%(ext)s",
            "quiet": True,
            "no_warnings": True,
            "allow_unplayable_formats": True,
            # don't auto postprocess - we'll handle conversion separately
            "postprocessors": [],
            # add some network retries
            "retries": 3,
            "continuedl": True,
        }

        log(f"Trying yt-dlp with format: {fmt}")
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                # capture info dict / internal logs by running download
                ydl.download([url])
        except Exception as e:
            s = str(e)
            s = ANSI_RE.sub("", s)  # strip any ANSI color codes
            errors.append(f"Attempt with format='{fmt}' failed: {s}")
            log(f"Attempt failed: {s}")
            # try next format
            continue

        # find downloaded file
        path = _find_temp_file(tmp_prefix)
        if not path:
            errors.append(f"Attempt with format='{fmt}' produced no file.")
            log("No file found after download.")
            continue

        # sanity size check
        try:
            size = Path(path).stat().st_size
        except Exception as e:
            errors.append(f"Could not stat downloaded file '{path}': {e}")
            log(f"Could not stat: {e}")
            continue

        if size < 2048:  # treat very small files as invalid
            errors.append(f"Downloaded file '{path}' is too small ({size} bytes) for format='{fmt}'.")
            log(f"Downloaded file is too small: {size} bytes. Will retry with another format.")
            # remove it and try another format
            try:
                Path(path).unlink()
            except Exception:
                pass
            continue

        # success
        log(f"Downloaded: {path} (size {size} bytes) using format {fmt}")
        return path

    # if we get here, all attempts failed
    combined = "\n".join(errors)
    helpful = (
        "All download attempts failed.\n\n"
        "Suggestions:\n"
        " - Update yt-dlp: run `pip install -U yt-dlp` or `yt-dlp -U`.\n"
        " - Run `yt-dlp -F <URL>` in a terminal to list available formats and try a specific one.\n"
        " - If the video is age/region restricted, provide browser cookies (cookies.txt) to yt-dlp.\n"
        " - If the video forces SABR/HLS, you may need a newer yt-dlp or to use ffmpeg externally.\n\n"
        "Debug output from attempts:\n" + combined
    )
    # raise a clear runtime error so the Streamlit UI can display message
    raise RuntimeError(helpful)
