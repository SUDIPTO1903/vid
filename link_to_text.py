from openai import OpenAI

client = OpenAI(api_key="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")  # put your API KEY here

def transcribe_audio(audio_file_path="yt_audio.wav"):
    print("\nTranscribing audio... Please wait...\n")

    with open(audio_file_path, "rb") as audio:
        transcript = client.audio.transcriptions.create(
            model="whisper-1",
            file=audio
        )

    # Print text only
    print("\n===== TRANSCRIPT =====\n")
    print(transcript.text)
    print("\n=======================\n")

    return transcript.text


# Run transcription
transcribe_audio()
