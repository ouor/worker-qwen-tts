import os
import base64
import torch
import soundfile as sf
import io
import requests
from qwen_tts import Qwen3TTSModel
import runpod
from runpod.serverless.utils import rp_upload
from runpod.serverless.utils.rp_validator import validate
import subprocess
import tempfile
import shutil
import socket
import ipaddress
from urllib.parse import urlparse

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
    """Save generated waveform, encode to libopus/ogg with ffmpeg, upload or return data URL.

    Returns: base64-encoded ogg/opus audio string (no data: prefix)
    """
    tmp_root = tempfile.mkdtemp(prefix=f"qwen_tts_{job_id}_", dir=os.getenv("TMPDIR", "/tmp"))
    try:
        wav_path = os.path.join(tmp_root, "output.wav")
        ogg_path = os.path.join(tmp_root, "output.ogg")

        # Save to wav file first
        sf.write(wav_path, wav_data, sr)

        # Convert to opus in ogg container (fixed policy)
        ff_cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", wav_path,
            "-c:a", "libopus",
            "-b:a", "96k",
            ogg_path
        ]
        subprocess.run(ff_cmd, check=True)

        with open(ogg_path, "rb") as f:
            audio_b64 = base64.b64encode(f.read()).decode("utf-8")

        return audio_b64
    finally:
        try:
            shutil.rmtree(tmp_root)
        except Exception:
            pass

def is_public_url(url: str) -> bool:
    """Basic SSRF protection: only allow http/https and public IPs."""
    try:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            return False
        host = parsed.hostname
        if not host:
            return False

        # Resolve host to IPs and ensure none are private/loopback/reserved
        for res in socket.getaddrinfo(host, None):
            ip = res[4][0]
            ip_obj = ipaddress.ip_address(ip)
            if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local or ip_obj.is_reserved or ip_obj.is_multicast:
                return False
        return True
    except Exception:
        return False


def download_file(url: str, max_bytes: int = 20 * 1024 * 1024) -> str:
    """Download URL to a temporary file safely (stream, timeout, size limit). Returns path."""
    tmp_fd, tmp_path = tempfile.mkstemp(prefix="ref_audio_", suffix="", dir=os.getenv("TMPDIR", "/tmp"))
    os.close(tmp_fd)
    try:
        with requests.get(url, stream=True, timeout=(5, 30)) as r:
            r.raise_for_status()
            total = 0
            with open(tmp_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        total += len(chunk)
                        if total > max_bytes:
                            raise ValueError("Downloaded file too large")
                        f.write(chunk)
        return tmp_path
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def ffprobe_has_audio(path: str) -> bool:
    """Run ffprobe and check if the file contains at least one audio stream."""
    try:
        cmd = [
            "ffprobe", "-v", "error",
            "-select_streams", "a",
            "-show_entries", "stream=index",
            "-of", "default=nw=1",
            path
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        return bool(res.stdout.strip())
    except Exception:
        return False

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
        # SSRF protection
        if not is_public_url(ref_audio_path):
            return {"error": "ref_audio URL is not allowed"}
        try:
            ref_audio_path = download_file(ref_audio_path)
            is_temp_file = True
        except Exception as e:
            return {"error": f"failed to download ref_audio: {str(e)}"}

    # Minimal format validation via ffprobe
    try:
        if not ffprobe_has_audio(ref_audio_path):
            return {"error": "ref_audio does not contain an audio stream"}
    except Exception as e:
        return {"error": f"ffprobe check failed: {str(e)}"}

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

        # Process output: enforce libopus/ogg and return structured audio object
        audio_b64 = _save_and_upload_audio(wavs[0], sr, job["id"])

        return {
            "output": {
                "audio": {
                    "data": audio_b64,
                    "mime_type": "audio/ogg; codecs=opus"
                }
            },
            "sampling_rate": sr,
            "seed": params['seed']
        }

    except Exception as err:
        import traceback
        traceback.print_exc()
        return {"error": str(err)}
    finally:
        if is_temp_file and os.path.exists(ref_audio_path):
            try:
                os.remove(ref_audio_path)
            except Exception:
                pass

if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
