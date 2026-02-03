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
