import os
import base64
import torch
import soundfile as sf
import io
import requests
from qwen_tts import Qwen3TTSModel
import runpod
from runpod.serverless.utils import rp_upload, rp_cleanup
from runpod.serverless.utils.rp_validator import validate

from schemas import INPUT_SCHEMA

torch.cuda.empty_cache()

class ModelHandler:
    def __init__(self):
        self.model = None
        self.load_model()

    def load_model(self):
        print("Loading Qwen3-TTS model...")
        self.model = Qwen3TTSModel.from_pretrained(
            "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
            device_map="cuda:0",
            dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            local_files_only=True, # Force load from pre-downloaded weights
        )
        print("Model loaded successfully.")

MODELS = ModelHandler()

def _save_and_upload_audio(wav_data, sr, job_id):
    os.makedirs(f"/{job_id}", exist_ok=True)
    audio_path = os.path.join(f"/{job_id}", "output.wav")
    
    # Save to wav file
    sf.write(audio_path, wav_data, sr)

    if os.environ.get("BUCKET_ENDPOINT_URL", False):
        # Implementation for cloud storage upload if needed
        # Note: rp_upload.upload_image exists, might need rp_upload.upload_file for generic files
        audio_url = rp_upload.upload_file(job_id, audio_path)
    else:
        with open(audio_path, "rb") as audio_file:
            audio_encoded = base64.b64encode(audio_file.read()).decode("utf-8")
            audio_url = f"data:audio/wav;base64,{audio_encoded}"

    rp_cleanup.clean([f"/{job_id}"])
    return audio_url

def download_file(url):
    response = requests.get(url)
    response.raise_for_status()
    # Save to a temporary location
    temp_path = "temp_ref_audio.wav"
    with open(temp_path, "wb") as f:
        f.write(response.content)
    return temp_path

@torch.inference_mode()
def handler(job):
    job_input = job["input"]

    # Input validation
    validated_input = validate(job_input, INPUT_SCHEMA)
    if "errors" in validated_input:
        return {"error": validated_input["errors"]}
    
    params = validated_input["validated_input"]

    # Handle reference audio (URL to local file)
    ref_audio_path = params['ref_audio']
    is_temp_file = False
    if ref_audio_path.startswith("http"):
        ref_audio_path = download_file(ref_audio_path)
        is_temp_file = True

    try:
        # Set seed if provided
        if params['seed'] is not None:
            torch.manual_seed(params['seed'])

        # Generate voice clone
        wavs, sr = MODELS.model.generate_voice_clone(
            text=params['text'],
            ref_audio=ref_audio_path,
            ref_text=params['ref_text']
        )

        # Process output
        audio_url = _save_and_upload_audio(wavs[0], sr, job["id"])

        return {
            "audio_url": audio_url,
            "sampling_rate": sr,
            "seed": params['seed']
        }

    except Exception as err:
        import traceback
        traceback.print_exc()
        return {"error": str(err)}
    finally:
        if is_temp_file and os.path.exists(ref_audio_path):
            os.remove(ref_audio_path)

if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
