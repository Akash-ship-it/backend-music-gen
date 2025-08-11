import modal
import os
from pathlib import Path

# Modal app for Hindi ACE-Step fine-tuning
app = modal.App("hindi-ace-step-training")

# Enhanced image with training dependencies
training_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg", "libsndfile1", "build-essential")
    .pip_install(
        "torch==2.1.0",
        "torchvision", 
        "torchaudio",
        "transformers>=4.35.0",
        "datasets",
        "librosa",
        "soundfile", 
        "mutagen",
        "lightning>=2.0.0",
        "tensorboard",
        "wandb",
        "accelerate",
        "peft",  # For LoRA
        "bitsandbytes"  # For quantization
    )
    .run_commands([
        "git clone https://github.com/ace-step/ACE-Step.git /tmp/ACE-Step",
        "cd /tmp/ACE-Step && pip install ."
    ])
    .env({
        "HF_HOME": "/.cache/huggingface",
        "WANDB_PROJECT": "hindi-ace-step-training",
        "CUDA_VISIBLE_DEVICES": "0"
    })
)

# Volumes for persistent storage
model_volume = modal.Volume.from_name("ace-step-models", create_if_missing=True)
dataset_volume = modal.Volume.from_name("hindi-dataset", create_if_missing=True)
checkpoint_volume = modal.Volume.from_name("hindi-checkpoints", create_if_missing=True)

# Secrets for Weights & Biases logging
training_secrets = modal.Secret.from_name("training-secrets")  # Should contain WANDB_API_KEY

@app.function(
    image=training_image,
    gpu="A100",  # Use A100 for faster training
    cpu=8,
    memory=32768,  # 32GB RAM
    volumes={
        "/models": model_volume,
        "/dataset": dataset_volume, 
        "/checkpoints": checkpoint_volume
    },
    secrets=[training_secrets],
    timeout=86400  # 24 hours timeout
)
def create_hindi_dataset(raw_data_path: str = "/dataset/raw_hindi_songs"):
    """
    Create properly formatted Hindi dataset for ACE-Step training
    This function runs the dataset creation inside Modal
    """
    import subprocess
    import sys
    
    # Install additional dependencies if needed
    subprocess.run([sys.executable, "-m", "pip", "install", "mutagen", "librosa"], check=True)
    
    # The dataset creation code (embedded version of the previous script)
    import os
    import json
    import librosa
    import mutagen
    from pathlib import Path
    from typing import List, Dict
    
    class HindiDatasetCreator:
        def __init__(self, raw_data_dir: str, output_data_dir: str = "/dataset/hindi_training_data"):
            self.raw_data_dir = Path(raw_data_dir)
            self.output_data_dir = Path(output_data_dir)
            self.output_data_dir.mkdir(exist_ok=True, parents=True)
            
            # Hindi-specific tags
            self.hindi_genres = [
                "bollywood", "classical indian", "folk indian", "qawwali", "ghazal", 
                "bhangra", "sufi", "devotional", "item song", "romantic bollywood",
                "sad bollywood", "dance bollywood", "punjabi", "hindi pop"
            ]
            
            self.common_instruments = [
                "tabla", "sitar", "harmonium", "flute", "veena", "santoor", "sarod",
                "dhol", "dholak", "shehnai", "violin", "keyboard", "drums", "guitar",
                "synthesizer", "bass"
            ]

        def extract_audio_features(self, audio_path: str) -> Dict:
            try:
                y, sr = librosa.load(audio_path, duration=30)
                tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
                
                chroma = librosa.feature.chroma_stft(y=y, sr=sr)
                key_idx = chroma.mean(axis=1).argmax()
                keys = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
                key = keys[key_idx]
                key_mode = "major" if chroma.mean(axis=1)[key_idx] > chroma.mean() else "minor"
                
                return {
                    "tempo": int(tempo),
                    "key": f"{key} {key_mode}",
                    "duration": librosa.get_duration(y=y, sr=sr)
                }
            except Exception as e:
                print(f"Error extracting features from {audio_path}: {e}")
                return {"tempo": 120, "key": "C major", "duration": 180}

        def generate_hindi_prompt_tags(self, audio_path: str, manual_tags: List[str] = None) -> List[str]:
            tags = []
            
            if manual_tags:
                tags.extend(manual_tags)
            
            features = self.extract_audio_features(audio_path)
            
            tempo = features.get("tempo", 120)
            if tempo < 90:
                tags.append("slow tempo")
            elif tempo > 130:
                tags.append("fast tempo")
            else:
                tags.append("medium tempo")
            
            tags.append(f"{tempo} bpm")
            tags.append(features.get("key", "C major"))
            
            # Default Hindi characteristics
            if not any(genre in " ".join(tags).lower() for genre in self.hindi_genres):
                tags.append("bollywood")
            
            if not any(vocal in " ".join(tags).lower() for vocal in ["male vocal", "female vocal", "duet"]):
                tags.append("male vocal")
            
            # Add common Hindi instruments
            default_instruments = ["tabla", "harmonium"]
            for instrument in default_instruments:
                if instrument not in " ".join(tags).lower():
                    tags.append(instrument)
            
            return tags

        def create_sample_files(self, audio_file: str, lyrics: str = "", 
                              manual_tags: List[str] = None, base_filename: str = None):
            audio_path = Path(audio_file)
            
            if not audio_path.exists():
                print(f"Audio file not found: {audio_path}")
                return False
            
            if base_filename:
                base_name = base_filename
            else:
                base_name = audio_path.stem
            
            # Copy audio file
            output_audio_path = self.output_data_dir / f"{base_name}.mp3"
            import shutil
            shutil.copy2(audio_path, output_audio_path)
            
            # Generate prompt tags
            prompt_tags = self.generate_hindi_prompt_tags(str(audio_path), manual_tags)
            
            # Create prompt file
            prompt_file = self.output_data_dir / f"{base_name}_prompt.txt"
            with open(prompt_file, 'w', encoding='utf-8') as f:
                f.write(", ".join(prompt_tags))
            
            # Create lyrics file
            lyrics_file = self.output_data_dir / f"{base_name}_lyrics.txt"
            with open(lyrics_file, 'w', encoding='utf-8') as f:
                if lyrics:
                    f.write(lyrics)
                else:
                    f.write("[Verse]\n(Hindi lyrics here)\n\n[Chorus]\n(Chorus here)")
            
            print(f"Created sample files for: {base_name}")
            return True

        def create_dataset_from_metadata(self, metadata_file: str):
            with open(metadata_file, 'r', encoding='utf-8') as f:
                metadata_dict = json.load(f)
            
            for i, (filename, data) in enumerate(metadata_dict.items()):
                audio_path = self.raw_data_dir / filename
                if audio_path.exists():
                    self.create_sample_files(
                        str(audio_path),
                        lyrics=data.get('lyrics', ''),
                        manual_tags=data.get('tags', []),
                        base_filename=f"hindi_song_{i+1:03d}"
                    )

    # Create dataset
    creator = HindiDatasetCreator(raw_data_path)
    
    # Check if metadata file exists
    metadata_file = "/dataset/hindi_songs_metadata.json"
    if os.path.exists(metadata_file):
        creator.create_dataset_from_metadata(metadata_file)
        print("Dataset created from metadata file")
    else:
        print(f"Metadata file not found at {metadata_file}")
        print("Please upload your metadata file to the dataset volume")
        return False
    
    return True

@app.function(
    image=training_image,
    volumes={"/dataset": dataset_volume},
    timeout=3600
)
def convert_to_hf_dataset(
    data_dir: str = "/dataset/hindi_training_data", 
    output_name: str = "hindi_lora_dataset",
    repeat_count: int = 2000
):
    """
    Convert the formatted dataset to Huggingface format
    """
    import subprocess
    import os
    
    # Change to ACE-Step directory
    os.chdir("/tmp/ACE-Step")
    
    # Run the conversion script
    cmd = [
        "python", "convert2hf_dataset.py",
        "--data_dir", data_dir,
        "--repeat_count", str(repeat_count),
        "--output_name", output_name
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode == 0:
        print("Dataset conversion successful!")
        print(result.stdout)
        return True
    else:
        print("Dataset conversion failed!")
        print(result.stderr)
        return False

@app.function(
    image=training_image,
    gpu="A100",
    cpu=8,
    memory=32768,
    volumes={
        "/models": model_volume,
        "/dataset": dataset_volume,
        "/checkpoints": checkpoint_volume
    },
    secrets=[training_secrets],
    timeout=86400  # 24 hours
)
def train_hindi_model(
    dataset_path: str = "/dataset/hindi_lora_dataset",
    exp_name: str = "hindi_bollywood_lora",
    max_steps: int = 10000,
    learning_rate: float = 1e-4,
    batch_size: int = 2,  # Smaller batch size due to GPU memory constraints
    every_n_train_steps: int = 1000,
    lora_r: int = 16,
    lora_alpha: int = 32
):
    """
    Fine-tune ACE-Step model on Hindi dataset
    """
    import subprocess
    import os
    import json
    
    # Change to ACE-Step directory
    os.chdir("/tmp/ACE-Step")
    
    # Create LoRA config for Hindi training
    lora_config = {
        "r": lora_r,
        "lora_alpha": lora_alpha,
        "target_modules": [
            "linear_q", "linear_k", "linear_v", 
            "to_q", "to_k", "to_v", "to_out.0"
        ]
    }
    
    config_path = "/tmp/hindi_lora_config.json"
    with open(config_path, 'w') as f:
        json.dump(lora_config, f, indent=2)
    
    # Prepare training command
    cmd = [
        "python", "trainer.py",
        "--dataset_path", dataset_path,
        "--exp_name", exp_name,
        "--max_steps", str(max_steps),
        "--learning_rate", str(learning_rate),
        "--accumulate_grad_batches", str(batch_size),
        "--every_n_train_steps", str(every_n_train_steps),
        "--logger_dir", "/checkpoints/logs/",
        "--checkpoint_dir", "/checkpoints/",
        "--lora_config_path", config_path,
        "--precision", "16",  # Use 16-bit precision for memory efficiency
        "--devices", "1",
        "--gradient_clip_val", "0.5"
    ]
    
    print("Starting Hindi ACE-Step training...")
    print(f"Command: {' '.join(cmd)}")
    
    # Run training
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    
    # Stream output
    for line in process.stdout:
        print(line, end='')
    
    process.wait()
    
    if process.returncode == 0:
        print("Training completed successfully!")
        return True
    else:
        print("Training failed!")
        return False

@app.function(
    image=training_image,
    gpu="L40S",
    volumes={
        "/models": model_volume,
        "/checkpoints": checkpoint_volume
    },
    timeout=3600
)
def test_hindi_generation(
    checkpoint_path: str = "/checkpoints/hindi_bollywood_lora/",
    prompt: str = "bollywood, romantic, male vocal, tabla, harmonium, slow tempo, emotional",
    lyrics: str = """[Verse]
तेरे प्यार में दीवाना हो गया
दिल मेरा आवारा हो गया

[Chorus]
इश्क़ ये कैसा है
दिल में बसा है""",
    output_path: str = "/tmp/hindi_test_output.wav"
):
    """
    Test the fine-tuned Hindi model
    """
    import os
    import sys
    sys.path.append("/tmp/ACE-Step")
    
    from acestep.pipeline_ace_step import ACEStepPipeline
    
    # Load the fine-tuned model
    model = ACEStepPipeline(
        checkpoint_dir=checkpoint_path,
        dtype="bfloat16",
        torch_compile=False,
        cpu_offload=False,
        overlapped_decode=False
    )
    
    # Generate Hindi song
    model(
        prompt=prompt,
        lyrics=lyrics,
        audio_duration=120,  # 2 minutes
        infer_step=60,
        guidance_scale=15.0,
        save_path=output_path
    )
    
    # Read the generated audio
    with open(output_path, 'rb') as f:
        audio_data = f.read()
    
    print(f"Hindi song generated! Size: {len(audio_data)} bytes")
    return audio_data

# Local entrypoint for running the full pipeline
@app.local_entrypoint()
def main():
    """
    Complete pipeline for Hindi ACE-Step fine-tuning
    """
    print("🎵 Starting Hindi ACE-Step Fine-tuning Pipeline 🎵")
    
    # Step 1: Create dataset
    print("Step 1: Creating Hindi dataset...")
    dataset_created = create_hindi_dataset.remote()
    if not dataset_created:
        print("❌ Dataset creation failed!")
        return
    
    # Step 2: Convert to HF format
    print("Step 2: Converting to Huggingface format...")
    conversion_success = convert_to_hf_dataset.remote()
    if not conversion_success:
        print("❌ Dataset conversion failed!")
        return
    
    # Step 3: Start training
    print("Step 3: Starting training...")
    training_success = train_hindi_model.remote(
        max_steps=5000,  # Reduced for testing
        learning_rate=1e-4
    )
    if not training_success:
        print("❌ Training failed!")
        return
    
    # Step 4: Test the model
    print("Step 4: Testing Hindi generation...")
    audio_data = test_hindi_generation.remote()
    
    # Save test output locally
    with open("hindi_test_output.wav", "wb") as f:
        f.write(audio_data)
    
    print("✅ Hindi ACE-Step fine-tuning complete!")
    print("🎵 Test audio saved as 'hindi_test_output.wav'")

# Utility function to upload dataset
@app.function(
    image=training_image,
    volumes={"/dataset": dataset_volume}
)
def upload_hindi_songs():
    """
    Helper function to upload Hindi songs to Modal volume
    Run this first to upload your data
    """
    print("Upload your Hindi songs to the /dataset/raw_hindi_songs directory")
    print("Also upload your hindi_songs_metadata.json file to /dataset/")
    print("Then run the main training pipeline")
    
    # Create directories
    os.makedirs("/dataset/raw_hindi_songs", exist_ok=True)
    
    # Create sample metadata template
    sample_metadata = {
        "sample_song_1.mp3": {
            "lyrics": """[Verse]
तेरे प्यार में दीवाना हो गया
दिल मेरा आवारा हो गया
हर सांस में तेरा नाम है
तू ही मेरा आराम है

[Chorus]
इश्क़ ये कैसा है
दिल में बसा है
तेरे बिना अधूरा सा
मेरा ये प्यार सा

[Verse]
चांदनी रातों में तेरी याद
सपनों में भी तू ही आद
हर खुशी में तेरा साथ है
तू ही मेरी बात है""",
            "tags": [
                "bollywood", "romantic", "male vocal", "slow tempo",
                "tabla", "harmonium", "flute", "emotional", "minor key",
                "90 bpm", "classical indian", "hindi"
            ]
        },
        "sample_song_2.mp3": {
            "lyrics": """[Verse]
नाचे दिल मेरा धमाके से
आज है पार्टी जमाके से
बजते ढोल की आवाज़ में
खो जाना है राज़ में

[Chorus]
डांस करो, गाना गाओ
खुशियों में मस्त हो जाओ
रंग-बिरंगी रातों में
सबको साथ लेकर आओ

[Bridge]
तालियों की गड़गड़ाहट
संगीत की मिठास
हर दिल में है उमंग
यही तो है जिंदगी का स्वाद""",
            "tags": [
                "bollywood", "dance", "energetic", "male vocal", "fast tempo",
                "dhol", "tabla", "synthesizer", "celebratory", "major key",
                "140 bpm", "item song", "hindi", "party"
            ]
        },
        "sample_song_3.mp3": {
            "lyrics": """[Verse]
सुनहरे सपनों की रानी
मेरी जिंदगी की कहानी
तेरी आंखों में छुपा है
प्यार का समंदर सा

[Chorus]
तू है मेरी जिंदगी
तू है मेरी खुशी
हर दम तेरे साथ में
बीते हैं ये घड़ियां

[Verse]
चुपके-चुपके दिल में आई
मोहब्बत की एक परछाई
अब तो लगता है ऐसे
जैसे मिल गई मंजिल""",
            "tags": [
                "bollywood", "romantic", "female vocal", "medium tempo",
                "sitar", "tabla", "flute", "emotional", "major key",
                "110 bpm", "classical indian", "hindi", "love song"
            ]
        }
    }
    
    import json
    with open("/dataset/hindi_songs_metadata.json", "w", encoding="utf-8") as f:
        json.dump(sample_metadata, f, indent=2, ensure_ascii=False)
    
    print("✅ Sample metadata template created at /dataset/hindi_songs_metadata.json")
    print("📁 Upload your Hindi MP3 files to /dataset/raw_hindi_songs/")
    print("✏️  Edit the metadata file with your actual song lyrics and tags")
    
    return True