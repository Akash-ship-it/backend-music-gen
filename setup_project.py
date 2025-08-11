#!/usr/bin/env python3
"""
Quick Setup Script for Hindi Music Generation Project
Run this script to automatically create the project structure and files
"""

import os
import json
import shutil
from pathlib import Path

def create_project_structure():
    """Create the complete project directory structure"""
    
    directories = [
        "training",
        "training/config", 
        "data_preparation",
        "data_preparation/raw_hindi_songs",
        "data_preparation/processed_dataset",
        "scripts"
    ]
    
    print("🏗️  Creating project structure...")
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✅ Created: {directory}/")
    
    print("✅ Project structure created!")

def create_sample_metadata():
    """Create a sample metadata file that user can fill out"""
    
    sample_metadata = {
        "_README": "Fill out this template with your actual Hindi songs. Delete this _README entry when done.",
        "_INSTRUCTIONS": {
            "lyrics": "Write Hindi lyrics in Devanagari script with [Verse] and [Chorus] structure",
            "tags": "Include: genre, vocal type, instruments, tempo, mood, key, 'hindi'"
        },
        "your_song_01.mp3": {
            "lyrics": """[Verse]
तेरे प्यार में दीवाना हो गया
दिल मेरा आवारा हो गया
हर सांस में तेरा नाम है
तू ही मेरा आराम है

[Chorus]
इश्क़ ये कैसा है
दिल में बसा है
तेरे बिना अधूरा सा
मेरा ये प्यार सा""",
            "tags": [
                "bollywood", "romantic", "male vocal", "slow tempo",
                "tabla", "harmonium", "flute", "emotional", "minor key",
                "90 bpm", "hindi", "love song"
            ]
        },
        "your_song_02.mp3": {
            "lyrics": """[Verse]
नाचे दिल मेरा धमाके से
आज है पार्टी जमाके से
बजते ढोल की आवाज़ में
खो जाना है राज़ में

[Chorus]
डांस करो, गाना गाओ
खुशियों में मस्त हो जाओ
रंग-बिरंगी रातों में
सबको साथ लेकर आओ""",
            "tags": [
                "bollywood", "dance", "energetic", "female vocal", "fast tempo",
                "dhol", "tabla", "synthesizer", "celebratory", "major key",
                "140 bpm", "item song", "hindi", "party"
            ]
        },
        "your_song_03.mp3": {
            "lyrics": """[Verse]
सुनहरे सपनों की रानी
मेरी जिंदगी की कहानी
तेरी आंखों में छुपा है
प्यार का समंदर सा

[Chorus]
तू है मेरी जिंदगी
तू है मेरी खुशी
हर दम तेरे साथ में
बीते हैं ये घड़ियां""",
            "tags": [
                "bollywood", "romantic", "female vocal", "medium tempo",
                "sitar", "tabla", "flute", "emotional", "major key",
                "110 bpm", "classical indian", "hindi", "love song"
            ]
        }
    }
    
    metadata_path = "data_preparation/hindi_songs_metadata.json"
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(sample_metadata, f, indent=2, ensure_ascii=False)
    
    print(f"✅ Created sample metadata: {metadata_path}")
    print("📝 Edit this file with your actual song information!")

def create_config_files():
    """Create configuration files"""
    
    # LoRA config
    lora_config = {
        "r": 16,
        "lora_alpha": 32,
        "target_modules": [
            "linear_q", "linear_k", "linear_v",
            "to_q", "to_k", "to_v", "to_out.0"
        ]
    }
    
    config_path = "training/config/hindi_lora_config.json"
    with open(config_path, 'w') as f:
        json.dump(lora_config, f, indent=2)
    
    print(f"✅ Created LoRA config: {config_path}")

def create_requirements_file():
    """Create updated requirements file"""
    
    requirements = """# Original requirements (keep your existing ones)
torch>=2.1.0
transformers>=4.35.0
datasets
librosa
soundfile
mutagen
lightning>=2.0.0
tensorboard
accelerate
peft
bitsandbytes
cloudinary
pydantic
fastapi
requests

# New Hindi-specific requirements  
indic-transliteration
devanagari-toolkit
"""
    
    with open("backend/requirements_updated.txt", 'w') as f:
        f.write(requirements.strip())
    
    print("✅ Created updated requirements: backend/requirements_updated.txt")

def create_simple_test_script():
    """Create a simple script to test if everything is set up correctly"""
    
    test_script = '''#!/usr/bin/env python3
"""
Simple test script to check if your setup is working
"""

import os
import json
from pathlib import Path

def check_setup():
    """Check if all files and directories are in place"""
    
    print("🔍 Checking project setup...")
    
    # Check directories
    required_dirs = [
        "training",
        "training/config",
        "data_preparation", 
        "data_preparation/raw_hindi_songs",
        "scripts",
        "backend"
    ]
    
    for directory in required_dirs:
        if Path(directory).exists():
            print(f"✅ {directory}")
        else:
            print(f"❌ Missing: {directory}")
    
    # Check files
    required_files = [
        "data_preparation/hindi_songs_metadata.json",
        "training/config/hindi_lora_config.json"
    ]
    
    for file_path in required_files:
        if Path(file_path).exists():
            print(f"✅ {file_path}")
        else:
            print(f"❌ Missing: {file_path}")
    
    # Check MP3 files
    mp3_files = list(Path("data_preparation/raw_hindi_songs").glob("*.mp3"))
    print(f"🎵 Found {len(mp3_files)} MP3 files in raw_hindi_songs/")
    
    if len(mp3_files) == 0:
        print("⚠️  No MP3 files found! Add your Hindi songs to data_preparation/raw_hindi_songs/")
    else:
        print("📝 Remember to update hindi_songs_metadata.json with your actual song info!")
    
    # Check metadata
    metadata_path = "data_preparation/hindi_songs_metadata.json"
    if Path(metadata_path).exists():
        with open(metadata_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        
        sample_songs = [k for k in metadata.keys() if not k.startswith('_')]
        print(f"📊 Metadata has {len(sample_songs)} song entries")
        
        if "your_song_01.mp3" in metadata:
            print("⚠️  Still using sample metadata - update with your actual songs!")
    
    print("\\n🎯 Next steps:")
    print("1. Add your Hindi MP3 files to data_preparation/raw_hindi_songs/")
    print("2. Edit data_preparation/hindi_songs_metadata.json with your song info")
    print("3. Run: pip install modal")
    print("4. Run: modal token new")
    print("5. Start training with the provided scripts!")

if __name__ == "__main__":
    check_setup()
'''
    
    with open("scripts/check_setup.py", 'w', encoding='utf-8') as f:
        f.write(test_script)
    
    os.chmod("scripts/check_setup.py", 0o755)  # Make executable
    print("✅ Created test script: scripts/check_setup.py")

def create_step_by_step_readme():
    """Create a simple README with next steps"""
    
    readme_content = """# Hindi Music Generation Setup

## ✅ Setup Complete!

Your project structure has been created. Here's what to do next:

### Step 1: Add Your Hindi Songs
1. Copy your Hindi/Bollywood MP3 files to: `data_preparation/raw_hindi_songs/`
2. Name them properly (no spaces, use underscores): `romantic_song_01.mp3`

### Step 2: Update Metadata  
1. Edit `data_preparation/hindi_songs_metadata.json`
2. Replace the sample entries with your actual songs
3. Add Hindi lyrics and appropriate tags for each song

### Step 3: Install Dependencies
```bash
cd backend
pip install -r requirements_updated.txt
pip install modal
```

### Step 4: Setup Modal
```bash
modal token new
```

### Step 5: Test Setup
```bash
python scripts/check_setup.py
```

### Step 6: Create Dataset
```bash
cd training
python create_dataset.py
```

### Step 7: Start Training
```bash
modal run train_model.py::main
```

## 🆘 Need Help?

If you get stuck:
1. Run `python scripts/check_setup.py` to see what's missing
2. Make sure MP3 filenames match entries in metadata.json exactly
3. Validate your JSON file online if you get JSON errors
4. Check Modal dashboard for training progress

## 📁 File Structure Created:

```
your-project/
├── backend/
├── training/
│   ├── config/
│   └── (add create_dataset.py and train_model.py here)
├── data_preparation/
│   ├── raw_hindi_songs/          ← Add your MP3s here
│   ├── hindi_songs_metadata.json ← Edit with your song info
│   └── processed_dataset/
└── scripts/
    └── check_setup.py
```

Good luck with your Hindi music generation project! 🎵
"""
    
    with open("README_SETUP.md", 'w') as f:
        f.write(readme_content)
    
    print("✅ Created setup guide: README_SETUP.md")

def main():
    """Run the complete setup process"""
    
    print("🚀 Setting up Hindi Music Generation Project...")
    print("=" * 50)
    
    # Check if we're in the right place
    if not Path("backend").exists():
        print("❌ Error: No 'backend' directory found!")
        print("Please run this script from your main project directory that contains the 'backend' folder")
        return
    
    # Create structure
    create_project_structure()
    print()
    
    # Create files
    create_sample_metadata()
    create_config_files() 
    create_requirements_file()
    create_simple_test_script()
    create_step_by_step_readme()
    
    print()
    print("🎉 Setup complete!")
    print("=" * 50)
    print("📖 Next steps:")
    print("1. Read README_SETUP.md for detailed instructions")
    print("2. Add your Hindi MP3 files to data_preparation/raw_hindi_songs/")
    print("3. Edit data_preparation/hindi_songs_metadata.json with your songs")
    print("4. Run: python scripts/check_setup.py")
    print()
    print("🔗 Then copy the training and backend code from the artifacts I provided!")

if __name__ == "__main__":
    main()