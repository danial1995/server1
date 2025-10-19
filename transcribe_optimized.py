import os
from tqdm.notebook import tqdm
import torch
import pandas as pd
from faster_whisper import WhisperModel, BatchedInferencePipeline
import subprocess
import time

# -------------------------------
# تابع گرفتن مدت زمان فایل با ffmpeg
def get_duration(file_path):
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries",
             "format=duration", "-of",
             "default=noprint_wrappers=1:nokey=1", file_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT
        )
        return float(result.stdout)
    except Exception as e:
        print(f"خطا در گرفتن مدت زمان {file_path}: {e}")
        return None

# -------------------------------
# بارگذاری مدل (OPTIMIZED - با int8 برای سرعت بیشتر)
print("Loading model...")
model = WhisperModel(
    "large-v3-turbo", 
    device="cuda", 
    compute_type="int8",  # استفاده از int8 برای سرعت بیشتر
    num_workers=4,  # استفاده از چند worker برای پردازش موازی
    cpu_threads=4  # بهینه‌سازی استفاده از CPU
)
batched_model = BatchedInferencePipeline(model=model)
print("Model loaded successfully!")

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
# لیست برای ذخیره داده‌ها
all_texts = []

# -------------------------------
# پردازش هر فایل (OPTIMIZED)
for audio_path in tqdm(all_files, desc="پردازش فایل‌ها"):
    start_time = time.time()  # شروع زمان‌سنجی

    # ترنسکریپت فایل فعلی (با تنظیمات بهینه‌شده)
    segments, info = batched_model.transcribe(
        audio_path,
        batch_size=64,  # افزایش batch size برای سرعت بیشتر
        beam_size=1,  # beam_size=1 سریع‌ترین است
        word_timestamps=False,
        task="transcribe",
        language="fa",
        vad_filter=True,  # فیلتر VAD برای حذف سکوت و سرعت بیشتر
        vad_parameters=dict(
            min_silence_duration_ms=500,  # حداقل طول سکوت
            threshold=0.5  # آستانه تشخیص صدا
        ),
        temperature=0,  # temperature=0 برای نتایج قطعی‌تر و سریع‌تر
        condition_on_previous_text=False  # غیرفعال کردن برای سرعت بیشتر
    )

    # پایان زمان پردازش
    processing_time = time.time() - start_time

    # تبدیل segmentها به متن کامل
    full_text = " ".join(segment.text for segment in segments)

    # گرفتن مدت زمان فایل صوتی یا ویدیویی با ffmpeg
    duration = get_duration(audio_path)

    # تعداد کلمات ترنسکریپت
    word_count = len(full_text.split())

    # محاسبه Real-Time Factor (نسبت سرعت پردازش)
    rtf = processing_time / duration if duration and duration > 0 else None

    # اضافه کردن داده به لیست
    all_texts.append({
        "file_path": audio_path,
        "transcript": full_text,
        "duration_sec": duration,
        "word_count": word_count,
        "processing_time_sec": processing_time,
        "real_time_factor": rtf
    })

# خالی کردن حافظه GPU بعد از پردازش همه فایل‌ها (نه بعد از هر فایل)
torch.cuda.empty_cache()

# -------------------------------
# نمایش نمونه خروجی فایل اول
if all_texts:
    print(f"\nنمونه خروجی فایل اول ({all_texts[0]['file_path']}):\n")
    print(all_texts[0]['transcript'])
    print(f"مدت زمان فایل: {all_texts[0]['duration_sec']} ثانیه")
    print(f"تعداد کلمات: {all_texts[0]['word_count']}")
    print(f"زمان پردازش: {all_texts[0]['processing_time_sec']:.2f} ثانیه")
    if all_texts[0]['real_time_factor']:
        print(f"Real-Time Factor: {all_texts[0]['real_time_factor']:.2f}x")

# -------------------------------
# محاسبه آمار کلی
total_duration = sum(item['duration_sec'] for item in all_texts if item['duration_sec'])
total_processing = sum(item['processing_time_sec'] for item in all_texts)
overall_rtf = total_processing / total_duration if total_duration > 0 else None

print(f"\n{'='*50}")
print(f"آمار کلی:")
print(f"تعداد کل فایل‌ها: {len(all_texts)}")
print(f"مجموع مدت زمان فایل‌ها: {total_duration/60:.2f} دقیقه")
print(f"مجموع زمان پردازش: {total_processing/60:.2f} دقیقه")
if overall_rtf:
    print(f"Real-Time Factor کلی: {overall_rtf:.2f}x")
    print(f"سرعت پردازش: {1/overall_rtf:.2f}x سریع‌تر از زمان واقعی")
print(f"{'='*50}\n")

# -------------------------------
# ذخیره همه داده‌ها در یک فایل Excel
df = pd.DataFrame(all_texts)
timestamp = time.strftime("%Y%m%d_%H%M%S")
output_excel = os.path.join("/content", f"all_transcripts_{timestamp}.xlsx")
df.to_excel(output_excel, index=False)

print(f"\nتمام متن‌ها و اطلاعات در فایل Excel '{output_excel}' ذخیره شد.")

# دانلود فایل در Google Colab
try:
    from google.colab import files
    files.download(output_excel)
    print(f"فایل برای دانلود آماده شد.")
except ImportError:
    print(f"فایل در مسیر {output_excel} ذخیره شد (خارج از محیط Colab).")
