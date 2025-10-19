import os
from tqdm.notebook import tqdm
import torch
import pandas as pd
from faster_whisper import WhisperModel, BatchedInferencePipeline
import subprocess
import time
import gc

# -------------------------------
# Optimized duration function with timeout
def get_duration(file_path):
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries",
             "format=duration", "-of",
             "default=noprint_wrappers=1:nokey=1", file_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=5  # Prevent hanging
        )
        return float(result.stdout)
    except Exception as e:
        print(f"خطا در گرفتن مدت زمان {file_path}: {e}")
        return None

# -------------------------------
# Load model once with optimizations
print("بارگذاری مدل بهینه...")
model = WhisperModel(
    "large-v3-turbo", 
    device="cuda", 
    compute_type="float16",
    # Additional optimizations
    cpu_threads=4,
    num_workers=1
)
batched_model = BatchedInferencePipeline(model=model)

# -------------------------------
# Path and file discovery
folder_path = "/content/holakoee_wav"

audio_video_extensions = (
    '.wav', '.mp3', '.m4a', '.aac', '.flac', '.ogg', '.opus', '.wma', '.aiff',
    '.webm', '.mp4', '.mov', '.mkv', '.avi', '.flv', '.wmv', '.mpeg', '.mpg'
)

all_files = [os.path.join(folder_path, f)
             for f in os.listdir(folder_path)
             if f.lower().endswith(audio_video_extensions)]

print(f"تعداد فایل‌ها: {len(all_files)}")

# -------------------------------
# Optimized processing parameters
BATCH_SIZE = 64  # Increased from 32 for faster processing
CHUNK_SIZE = 15  # Process files in chunks to manage memory

all_texts = []
start_total = time.time()

# Process files in chunks
file_chunks = [all_files[i:i + CHUNK_SIZE] for i in range(0, len(all_files), CHUNK_SIZE)]

for chunk_idx, file_chunk in enumerate(tqdm(file_chunks, desc="پردازش دسته‌ها")):
    print(f"پردازش دسته {chunk_idx + 1}/{len(file_chunks)}")
    
    for audio_path in tqdm(file_chunk, desc="فایل‌های دسته", leave=False):
        start_time = time.time()

        try:
            # Optimized transcription with better parameters
            segments, info = batched_model.transcribe(
                audio_path,
                batch_size=BATCH_SIZE,
                beam_size=1,  # Keep for speed
                word_timestamps=False,
                task="transcribe",
                language="fa",
                # Speed optimizations
                vad_filter=True,  # Voice Activity Detection
                vad_parameters=dict(min_silence_duration_ms=300),
                temperature=0.0,  # Deterministic, faster
                compression_ratio_threshold=2.4,
                log_prob_threshold=-1.0,
                no_speech_threshold=0.6,
                # Additional speed settings
                condition_on_previous_text=False,  # Faster processing
                initial_prompt=None
            )

            processing_time = time.time() - start_time
            full_text = " ".join(segment.text for segment in segments)
            duration = get_duration(audio_path)
            word_count = len(full_text.split())

            all_texts.append({
                "file_path": audio_path,
                "transcript": full_text,
                "duration_sec": duration,
                "word_count": word_count,
                "processing_time_sec": processing_time
            })

        except Exception as e:
            print(f"خطا در پردازش {audio_path}: {e}")
            all_texts.append({
                "file_path": audio_path,
                "transcript": f"خطا: {str(e)}",
                "duration_sec": get_duration(audio_path),
                "word_count": 0,
                "processing_time_sec": 0
            })

    # Memory cleanup after each chunk
    torch.cuda.empty_cache()
    gc.collect()
    
    # Show progress stats
    if all_texts:
        avg_processing_time = sum(t['processing_time_sec'] for t in all_texts) / len(all_texts)
        print(f"میانگین زمان پردازش: {avg_processing_time:.2f} ثانیه در فایل")

total_time = time.time() - start_total

# -------------------------------
# Results and statistics
if all_texts:
    successful_transcripts = [t for t in all_texts if not t['transcript'].startswith('خطا:')]
    
    print(f"\n=== آمار نهایی ===")
    print(f"تعداد کل فایل‌ها: {len(all_texts)}")
    print(f"ترنسکریپت‌های موفق: {len(successful_transcripts)}")
    print(f"زمان کل: {total_time:.2f} ثانیه")
    
    if successful_transcripts:
        total_audio_time = sum(t['duration_sec'] for t in successful_transcripts if t['duration_sec'])
        total_processing = sum(t['processing_time_sec'] for t in successful_transcripts)
        speed_ratio = total_audio_time / total_processing if total_processing > 0 else 0
        
        print(f"مجموع زمان صوتی: {total_audio_time:.2f} ثانیه")
        print(f"مجموع زمان پردازش: {total_processing:.2f} ثانیه")
        print(f"نسبت سرعت: {speed_ratio:.2f}x")
        
        # Sample output
        print(f"\nنمونه خروجی فایل اول ({all_texts[0]['file_path']}):\n")
        print(all_texts[0]['transcript'][:300] + "..." if len(all_texts[0]['transcript']) > 300 else all_texts[0]['transcript'])
        print(f"مدت زمان فایل: {all_texts[0]['duration_sec']} ثانیه")
        print(f"تعداد کلمات: {all_texts[0]['word_count']}")
        print(f"زمان پردازش: {all_texts[0]['processing_time_sec']:.2f} ثانیه")

# -------------------------------
# Save results with timestamp
timestamp = int(time.time())
df = pd.DataFrame(all_texts)
output_excel = f"/content/all_transcripts_fast_{timestamp}.xlsx"
df.to_excel(output_excel, index=False)

print(f"\nتمام متن‌ها و اطلاعات در فایل Excel '{output_excel}' ذخیره شد.")

# Download for Colab
try:
    from google.colab import files
    files.download(output_excel)
except ImportError:
    print("فایل آماده دانلود است")

print("\n✅ پردازش با بهینه‌سازی‌های سرعت تکمیل شد!")