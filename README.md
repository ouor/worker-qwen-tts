# Qwen-TTS RunPod Worker

This is a serverless worker for [Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) running on RunPod.

## Input Parameters

| Parameter | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `text` | `str` | Yes | The text to be converted to speech. |
| `ref_audio` | `str` | Yes | URL or local path to the reference audio for voice cloning. |
| `ref_text` | `str` | Yes | The transcription of the reference audio. |
| `seed` | `int` | No | Random seed for reproducibility. |

## Example Request

```json
{
  "input": {
    "text": "Hello world, this is a test.",
    "ref_audio": "https://example.com/voice.wav",
    "ref_text": "Reference audio transcription goes here.",
    "seed": 42
  }
}
```

## Local Testing

You can use `test_input.json` to test the handler locally if you have the environment set up.

## Output Format

The worker always returns generated audio encoded with Opus in an Ogg container. The response structure is fixed to avoid client-side ambiguity:

- Codec: `libopus`
- Container: `ogg`
- MIME Type: `audio/ogg; codecs=opus`

The response uses a structured `output.audio` object. `data` is a base64-encoded Ogg/Opus payload (plain base64 string), and `mime_type` explicitly states the MIME type.

Example response:

```json
{
  "output": {
    "audio": {
      "data": "BASE64_ENCODED_OGG_OPUS",
      "mime_type": "audio/ogg; codecs=opus"
    }
  },
  "sampling_rate": 24000,
  "seed": 42
}
```

Notes:
- The worker will not return WAV or other formats; clients should decode the base64 payload and play the Ogg/Opus audio.
- If a cloud bucket is configured (`BUCKET_ENDPOINT_URL`), the worker may attempt a best-effort upload, but the base64 data is always included in the response to ensure compatibility.
