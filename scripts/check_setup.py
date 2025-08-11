#!/usr/bin/env python3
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
    
    print("\n🎯 Next steps:")
    print("1. Add your Hindi MP3 files to data_preparation/raw_hindi_songs/")
    print("2. Edit data_preparation/hindi_songs_metadata.json with your song info")
    print("3. Run: pip install modal")
    print("4. Run: modal token new")
    print("5. Start training with the provided scripts!")

if __name__ == "__main__":
    check_setup()
