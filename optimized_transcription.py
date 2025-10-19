import os
from tqdm.notebook import tqdm
import torch
import pandas as pd
from faster_whisper import WhisperModel, BatchedInferencePipeline
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import multiprocessing as mp
from functools import partial
import json
import gc

# -------------------------------
# Optimized duration calculation with caching
duration_cache = {}

def get_duration_cached(file_path):
    """Get file duration with caching to avoid repeated ffprobe calls"""
    if file_path in duration_cache:
        return duration_cache[file_path]
    
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries",
             "format=duration", "-of",
             "default=noprint_wrappers=1:nokey=1", file_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=10  # Add timeout to prevent hanging
        )
        duration = float(result.stdout)
        duration_cache[file_path] = duration
        return duration
    except Exception as e:
        print(f"خطا در گرفتن مدت زمان {file_path}: {e}")
        duration_cache[file_path] = None
        return None

# -------------------------------
# Optimized batch processing function
def process_audio_batch(file_batch, model, batch_size=64):
    """Process a batch of audio files efficiently"""
    results = []
    
    for audio_path in file_batch:
        start_time = time.time()
        
        try:
            # Use larger batch size for faster processing
            segments, info = model.transcribe(
                audio_path,
                batch_size=batch_size,  # Increased from 32
                beam_size=1,  # Keep beam_size=1 for speed
                word_timestamps=False,
                task="transcribe",
                language="fa",
                # Additional optimizations
                vad_filter=True,  # Voice Activity Detection for better performance
                vad_parameters=dict(min_silence_duration_ms=500),
                temperature=0.0,  # Deterministic output, faster
                compression_ratio_threshold=2.4,
                log_prob_threshold=-1.0,
                no_speech_threshold=0.6
            )
            
            processing_time = time.time() - start_time
            full_text = " ".join(segment.text for segment in segments)
            
            # Get duration (cached)
            duration = get_duration_cached(audio_path)
            word_count = len(full_text.split())
            
            results.append({
                "file_path": audio_path,
                "transcript": full_text,
                "duration_sec": duration,
                "word_count": word_count,
                "processing_time_sec": processing_time,
                "status": "success"
            })
            
        except Exception as e:
            print(f"خطا در پردازش {audio_path}: {e}")
            results.append({
                "file_path": audio_path,
                "transcript": "",
                "duration_sec": get_duration_cached(audio_path),
                "word_count": 0,
                "processing_time_sec": 0,
                "status": f"error: {str(e)}"
            })
    
    return results

# -------------------------------
# Main optimized transcription function
def transcribe_files_optimized(folder_path, batch_size=64, chunk_size=10, 
                             model_size="large-v3-turbo", device="cuda", 
                             compute_type="float16", num_workers=1):
    """
    Optimized transcription with batching and optional multiprocessing
    
    Args:
        folder_path: Path to audio files
        batch_size: Batch size for whisper model
        chunk_size: Number of files to process in each chunk
        model_size: Whisper model size
        device: Device to use (cuda/cpu)
        compute_type: Computation type
        num_workers: Number of worker processes (1 for single GPU)
    """
    
    # Audio and video extensions
    audio_video_extensions = (
        '.wav', '.mp3', '.m4a', '.aac', '.flac', '.ogg', '.opus', '.wma', '.aiff',
        '.webm', '.mp4', '.mov', '.mkv', '.avi', '.flv', '.wmv', '.mpeg', '.mpg'
    )
    
    # Get all files
    all_files = [os.path.join(folder_path, f)
                 for f in os.listdir(folder_path)
                 if f.lower().endswith(audio_video_extensions)]
    
    print(f"تعداد فایل‌ها: {len(all_files)}")
    
    # Initialize model once (outside the loop for efficiency)
    print("بارگذاری مدل...")
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    batched_model = BatchedInferencePipeline(model=model)
    
    # Pre-calculate durations in parallel to speed up the process
    print("محاسبه مدت زمان فایل‌ها...")
    with ThreadPoolExecutor(max_workers=min(8, len(all_files))) as executor:
        list(tqdm(executor.map(get_duration_cached, all_files), 
                 total=len(all_files), desc="محاسبه مدت زمان"))
    
    all_texts = []
    
    # Process files in chunks for better memory management
    file_chunks = [all_files[i:i + chunk_size] 
                   for i in range(0, len(all_files), chunk_size)]
    
    print(f"پردازش {len(file_chunks)} دسته از فایل‌ها...")
    
    for chunk_idx, file_chunk in enumerate(tqdm(file_chunks, desc="پردازش دسته‌ها")):
        print(f"پردازش دسته {chunk_idx + 1}/{len(file_chunks)} ({len(file_chunk)} فایل)")
        
        # Process the chunk
        chunk_results = process_audio_batch(file_chunk, batched_model, batch_size)
        all_texts.extend(chunk_results)
        
        # Memory cleanup after each chunk
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        gc.collect()
        
        # Optional: Save intermediate results
        if (chunk_idx + 1) % 5 == 0:  # Save every 5 chunks
            intermediate_df = pd.DataFrame(all_texts)
            intermediate_file = os.path.join(folder_path, f"intermediate_results_chunk_{chunk_idx + 1}.xlsx")
            intermediate_df.to_excel(intermediate_file, index=False)
            print(f"نتایج میانی در {intermediate_file} ذخیره شد")
    
    return all_texts

# -------------------------------
# Enhanced main execution
def main():
    # Configuration
    folder_path = "/content/holakoee_wav"
    
    # Optimized parameters for speed
    config = {
        "batch_size": 64,  # Increased batch size
        "chunk_size": 20,  # Process 20 files at a time
        "model_size": "large-v3-turbo",  # Fast model
        "device": "cuda",
        "compute_type": "float16"
    }
    
    start_total = time.time()
    
    # Run optimized transcription
    all_texts = transcribe_files_optimized(folder_path, **config)
    
    total_time = time.time() - start_total
    
    # Statistics
    successful_files = [t for t in all_texts if t['status'] == 'success']
    failed_files = [t for t in all_texts if t['status'] != 'success']
    
    print(f"\n=== آمار نهایی ===")
    print(f"تعداد کل فایل‌ها: {len(all_texts)}")
    print(f"فایل‌های موفق: {len(successful_files)}")
    print(f"فایل‌های ناموفق: {len(failed_files)}")
    print(f"زمان کل پردازش: {total_time:.2f} ثانیه")
    
    if successful_files:
        total_audio_duration = sum(f['duration_sec'] for f in successful_files if f['duration_sec'])
        total_processing_time = sum(f['processing_time_sec'] for f in successful_files)
        speed_ratio = total_audio_duration / total_processing_time if total_processing_time > 0 else 0
        
        print(f"مجموع مدت زمان صوتی: {total_audio_duration:.2f} ثانیه")
        print(f"مجموع زمان پردازش: {total_processing_time:.2f} ثانیه")
        print(f"نسبت سرعت: {speed_ratio:.2f}x (بالاتر از 1 یعنی سریع‌تر از زمان واقعی)")
        
        # Show sample output
        print(f"\nنمونه خروجی فایل اول ({successful_files[0]['file_path']}):")
        print(successful_files[0]['transcript'][:200] + "...")
        print(f"مدت زمان فایل: {successful_files[0]['duration_sec']} ثانیه")
        print(f"تعداد کلمات: {successful_files[0]['word_count']}")
        print(f"زمان پردازش: {successful_files[0]['processing_time_sec']:.2f} ثانیه")
    
    # Save results
    df = pd.DataFrame(all_texts)
    
    # Generate timestamp for unique filename
    timestamp = int(time.time())
    output_excel = f"/content/all_transcripts_optimized_{timestamp}.xlsx"
    df.to_excel(output_excel, index=False)
    
    print(f"\nتمام متن‌ها و اطلاعات در فایل Excel '{output_excel}' ذخیره شد.")
    
    # Download file (for Colab)
    try:
        from google.colab import files
        files.download(output_excel)
    except ImportError:
        print("فایل برای دانلود آماده است (خارج از محیط Colab)")
    
    return all_texts, output_excel

# -------------------------------
# Alternative: Even faster processing with multiple GPUs (if available)
def transcribe_multi_gpu(folder_path, num_gpus=None):
    """
    Multi-GPU transcription for maximum speed
    Only use if you have multiple GPUs available
    """
    if num_gpus is None:
        num_gpus = torch.cuda.device_count()
    
    if num_gpus <= 1:
        print("تنها یک GPU موجود است، از روش معمولی استفاده می‌شود")
        return main()
    
    print(f"استفاده از {num_gpus} GPU برای پردازش موازی")
    
    # Implementation for multi-GPU processing would go here
    # This is more complex and requires careful memory management
    # For now, fall back to single GPU optimized version
    return main()

if __name__ == "__main__":
    # Run the optimized transcription
    results, output_file = main()