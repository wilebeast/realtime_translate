import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import whisper
import torch
import sounddevice as sd
import numpy as np
import queue
import threading
import time
from transformers import MarianMTModel, MarianTokenizer
import pyttsx3

# ===== 配置参数 =====
SAMPLE_RATE = 16000        # Whisper 要求 16kHz
CHUNK_DURATION = 3         # 每次录音 3 秒（可调）
MODEL_SIZE = "small"       # base / small / medium（越大越准，越慢）
USE_GPU = torch.cuda.is_available()
INPUT_SAMPLE_RATE = None

# ===== 初始化模型 =====
print("Loading Whisper model...")
whisper_model = whisper.load_model(MODEL_SIZE)

print("Loading translation model...")
trans_tokenizer = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-zh-en")
trans_model = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-zh-en")
if USE_GPU:
    trans_model.to("cuda")

print("Initializing TTS engine...")
tts_engine = pyttsx3.init()
tts_engine.setProperty('rate', 160)   # 语速
tts_engine.setProperty('voice', 'en') # 英文语音（macOS/Windows 自动选）

# ===== 音频队列 =====
audio_queue = queue.Queue()
is_running = True

def choose_input_device():
    env_value = os.getenv("AUDIO_INPUT_DEVICE")
    if env_value:
        return int(env_value)

    try:
        default_input_device = sd.default.device[0]
        if default_input_device is not None and default_input_device != -1:
            sd.query_devices(default_input_device)
            return default_input_device
    except Exception:
        pass

    try:
        devices = sd.query_devices()
    except Exception:
        devices = []

    preferred_keywords = ("microphone", "mic", "麦克风")
    input_candidates = [
        (idx, info)
        for idx, info in enumerate(devices)
        if info.get("max_input_channels", 0) > 0
    ]
    for idx, info in input_candidates:
        name = (info.get("name") or "").lower()
        if any(k in name for k in preferred_keywords):
            return idx

    if input_candidates:
        return input_candidates[0][0]

    raise RuntimeError("No input audio device found. Set AUDIO_INPUT_DEVICE to a valid index.")

def resample_audio(audio, input_sample_rate, target_sample_rate):
    if input_sample_rate == target_sample_rate:
        return audio
    if len(audio) == 0:
        return audio

    target_length = int(round(len(audio) * target_sample_rate / input_sample_rate))
    if target_length <= 0:
        return np.zeros(0, dtype=np.float32)

    x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=target_length, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)

# ===== 录音回调函数 =====
def audio_callback(indata, frames, time, status):
    if status:
        print(status)
    audio_queue.put(indata.copy())

# ===== 处理线程 =====
def process_audio():
    buffer = np.zeros(0, dtype=np.float32)
    while is_running:
        try:
            chunk = audio_queue.get(timeout=1)
            chunk = chunk.flatten()
            buffer = np.concatenate([buffer, chunk])

            # 当缓冲达到 CHUNK_DURATION 秒
            frames_needed = int(INPUT_SAMPLE_RATE * CHUNK_DURATION)
            if len(buffer) >= frames_needed:
                # 归一化到 [-1, 1]
                audio_data = buffer[:frames_needed].astype(np.float32)
                buffer = buffer[frames_needed:]
                audio_data = resample_audio(audio_data, INPUT_SAMPLE_RATE, SAMPLE_RATE)

                # Whisper 识别（中文）
                result = whisper_model.transcribe(
                    audio_data,
                    language="zh",
                    fp16=False if not USE_GPU else True
                )
                chinese_text = result["text"].strip()
                if chinese_text:
                    print(f"[中文] {chinese_text}")

                    # 翻译成英文
                    inputs = trans_tokenizer(chinese_text, return_tensors="pt", padding=True)
                    if USE_GPU:
                        inputs = {k: v.to("cuda") for k, v in inputs.items()}
                    translated = trans_model.generate(**inputs)
                    english_text = trans_tokenizer.decode(translated[0], skip_special_tokens=True)
                    print(f"[英文] {english_text}")

                    # TTS 播放
                    tts_engine.say(english_text)
                    tts_engine.runAndWait()  # 阻塞直到说完

        except queue.Empty:
            continue
        except Exception as e:
            print("Error:", e)

# ===== 主程序 =====
if __name__ == "__main__":
    print("🎙️ 开始录音... 请说话（中文）")
    print("按 Ctrl+C 停止")

    input_device = choose_input_device()
    device_name = sd.query_devices(input_device).get("name", str(input_device))
    print(f"Input device: {input_device} ({device_name})")
    INPUT_SAMPLE_RATE = int(sd.query_devices(input_device).get("default_samplerate", SAMPLE_RATE))
    print(f"Input sample rate: {INPUT_SAMPLE_RATE}")

    # 启动处理线程
    worker = threading.Thread(target=process_audio, daemon=True)
    worker.start()

    # 开始录音流
    try:
        with sd.InputStream(
            device=input_device,
            channels=1,
            samplerate=INPUT_SAMPLE_RATE,
            dtype="float32",
            callback=audio_callback,
            blocksize=int(INPUT_SAMPLE_RATE * CHUNK_DURATION)
        ):
            try:
                while True:
                    time.sleep(0.1)
            except KeyboardInterrupt:
                print("\n🛑 停止中...")
    except Exception as e:
        print("Audio input error:", e)
        try:
            print("Available devices:")
            for i, info in enumerate(sd.query_devices()):
                if info.get("max_input_channels", 0) > 0:
                    print(f"  {i}: {info.get('name')}")
        except Exception:
            pass
    finally:
        is_running = False
        worker.join(timeout=2)
        try:
            tts_engine.stop()
        except Exception:
            pass
