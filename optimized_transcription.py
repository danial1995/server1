import os
from tqdm.notebook import tqdm
import torch
import pandas as pd
from faster_whisper import WhisperModel, BatchedInferencePipeline
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import multiprocessing as mp
from datetime import datetime

# -------------------------------
# تابع گرفتن مدت زمان فایل با ffmpeg
def get_duration(file_path):
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries",
             "format=duration", "-of",
             "default=noprint_wrappers=1:nokey=1", file_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=30  # اضافه کردن timeout
        )
        return float(result.stdout)
    except Exception as e:
        print(f"خطا در گرفتن مدت زمان {file_path}: {e}")
        return None

# -------------------------------
# تابع پردازش یک فایل
def process_single_file(audio_path, model, batch_size=32):
    """پردازش یک فایل صوتی"""
    start_time = time.time()
    
    try:
        # ترنسکریپت فایل
        segments, info = model.transcribe(
            audio_path,
            batch_size=batch_size,
            beam_size=1,
            word_timestamps=False,
            task="transcribe",
            language="fa",
            vad_filter=True,  # فعال کردن VAD برای سرعت بیشتر
            vad_parameters=dict(min_silence_duration_ms=500)
        )
        
        # تبدیل segmentها به متن کامل
        full_text = " ".join(segment.text for segment in segments)
        
        # گرفتن مدت زمان فایل
        duration = get_duration(audio_path)
        
        # تعداد کلمات
        word_count = len(full_text.split())
        
        processing_time = time.time() - start_time
        
        return {
            "file_path": audio_path,
            "transcript": full_text,
            "duration_sec": duration,
            "word_count": word_count,
            "processing_time_sec": processing_time,
            "status": "success"
        }
        
    except Exception as e:
        print(f"خطا در پردازش {audio_path}: {e}")
        return {
            "file_path": audio_path,
            "transcript": "",
            "duration_sec": None,
            "word_count": 0,
            "processing_time_sec": time.time() - start_time,
            "status": f"error: {str(e)}"
        }

# -------------------------------
# تابع پردازش دسته‌ای فایل‌ها
def process_files_batch(file_batch, model, batch_size=32):
    """پردازش دسته‌ای فایل‌ها"""
    results = []
    for audio_path in file_batch:
        result = process_single_file(audio_path, model, batch_size)
        results.append(result)
        # خالی کردن حافظه GPU بعد از هر فایل
        torch.cuda.empty_cache()
    return results

# -------------------------------
# بارگذاری مدل (فعال کردن کد)
print("در حال بارگذاری مدل...")
model = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")
print("مدل بارگذاری شد!")

# -------------------------------
# مسیر پوشه فایل‌ها
folder_path = "/content/holakoee_wav"

# فرمت‌های صوتی و ویدیویی رایج
audio_video_extensions = (
    '.wav', '.mp3', '.m4a', '.aac', '.flac', '.ogg', '.opus', '.wma', '.aiff',
    '.webm', '.mp4', '.mov', '.mkv', '.avi', '.flv', '.wmv', '.mpeg', '.mpg'
)

# گرفتن لیست تمام فایل‌ها
all_files = [os.path.join(folder_path, f)
             for f in os.listdir(folder_path)
             if f.lower().endswith(audio_video_extensions)]

print(f"تعداد فایل‌ها: {len(all_files)}")

# -------------------------------
# تنظیمات بهینه‌سازی
BATCH_SIZE = 64  # افزایش batch size
MAX_WORKERS = min(4, mp.cpu_count())  # تعداد workerها
FILES_PER_BATCH = 8  # تعداد فایل در هر batch

# تقسیم فایل‌ها به batchهای کوچکتر
file_batches = [all_files[i:i + FILES_PER_BATCH] 
                for i in range(0, len(all_files), FILES_PER_BATCH)]

print(f"تعداد batchها: {len(file_batches)}")
print(f"تعداد workerها: {MAX_WORKERS}")

# -------------------------------
# لیست برای ذخیره داده‌ها
all_texts = []
start_time_total = time.time()

# -------------------------------
# پردازش موازی فایل‌ها
print("شروع پردازش موازی...")

# استفاده از ThreadPoolExecutor برای پردازش موازی
with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
    # ارسال تمام batchها به executor
    future_to_batch = {
        executor.submit(process_files_batch, batch, model, BATCH_SIZE): batch 
        for batch in file_batches
    }
    
    # پردازش نتایج
    for future in tqdm(as_completed(future_to_batch), 
                      total=len(file_batches), 
                      desc="پردازش batchها"):
        try:
            batch_results = future.result()
            all_texts.extend(batch_results)
            
            # نمایش پیشرفت
            completed_files = len(all_texts)
            print(f"تکمیل شده: {completed_files}/{len(all_files)} فایل")
            
        except Exception as e:
            print(f"خطا در پردازش batch: {e}")

# -------------------------------
# محاسبه آمار کلی
total_processing_time = time.time() - start_time_total
successful_transcripts = [t for t in all_texts if t['status'] == 'success']
failed_transcripts = [t for t in all_texts if t['status'] != 'success']

print(f"\n=== آمار کلی ===")
print(f"کل فایل‌ها: {len(all_files)}")
print(f"موفق: {len(successful_transcripts)}")
print(f"ناموفق: {len(failed_transcripts)}")
print(f"زمان کل پردازش: {total_processing_time:.2f} ثانیه")
print(f"میانگین زمان هر فایل: {total_processing_time/len(all_files):.2f} ثانیه")

# -------------------------------
# نمایش نمونه خروجی فایل اول موفق
if successful_transcripts:
    print(f"\nنمونه خروجی فایل اول ({successful_transcripts[0]['file_path']}):\n")
    print(successful_transcripts[0]['transcript'])
    print(f"مدت زمان فایل: {successful_transcripts[0]['duration_sec']} ثانیه")
    print(f"تعداد کلمات: {successful_transcripts[0]['word_count']}")
    print(f"زمان پردازش: {successful_transcripts[0]['processing_time_sec']:.2f} ثانیه")

# -------------------------------
# ذخیره همه داده‌ها در یک فایل Excel
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
df = pd.DataFrame(all_texts)
output_excel = f"/content/all_transcripts_{timestamp}.xlsx"
df.to_excel(output_excel, index=False)

print(f"\nتمام متن‌ها و اطلاعات در فایل Excel '{output_excel}' ذخیره شد.")

# دانلود فایل (فقط در Google Colab)
try:
    from google.colab import files
    files.download(output_excel)
    print("فایل Excel دانلود شد!")
except ImportError:
    print("این کد در محیط Google Colab اجرا نمی‌شود. فایل در مسیر مشخص شده ذخیره شد.")

# -------------------------------
# نمایش فایل‌های ناموفق
if failed_transcripts:
    print(f"\nفایل‌های ناموفق ({len(failed_transcripts)} فایل):")
    for failed in failed_transcripts:
        print(f"- {failed['file_path']}: {failed['status']}")