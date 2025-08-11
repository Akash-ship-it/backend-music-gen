#!/usr/bin/env python3
"""
Hindi/Bollywood Dataset Creator for ACE-Step Fine-tuning
This script helps create properly formatted datasets for training ACE-Step on Hindi songs
"""

import os
import json
import re
from pathlib import Path
from typing import List, Dict, Optional
import librosa
import mutagen
from mutagen.id3 import ID3NoHeaderError

class HindiDatasetCreator:
    def __init__(self, raw_data_dir: str, output_data_dir: str = "./data"):
        """
        Initialize the dataset creator
        
        Args:
            raw_data_dir: Directory containing raw Hindi/Bollywood audio files
            output_data_dir: Directory where formatted dataset will be created
        """
        self.raw_data_dir = Path(raw_data_dir)
        self.output_data_dir = Path(output_data_dir)
        self.output_data_dir.mkdir(exist_ok=True)
        
        # Hindi/Bollywood specific audio characteristics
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
        
        self.vocal_types = [
            "male vocal", "female vocal", "duet", "chorus", "playback singing",
            "classical vocal", "folk vocal", "sufi vocal"
        ]
        
        self.moods = [
            "romantic", "emotional", "energetic", "devotional", "sad", "happy",
            "dance", "celebratory", "melancholic", "passionate", "spiritual",
            "nostalgic", "uplifting"
        ]

    def extract_audio_features(self, audio_path: str) -> Dict:
        """Extract audio features like tempo, key, etc."""
        try:
            y, sr = librosa.load(audio_path, duration=30)  # Load first 30 seconds for analysis
            
            # Extract tempo
            tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
            
            # Extract key (simplified)
            chroma = librosa.feature.chroma_stft(y=y, sr=sr)
            key_idx = chroma.mean(axis=1).argmax()
            keys = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
            key = keys[key_idx]
            
            # Detect if major or minor (simplified)
            key_mode = "major" if chroma.mean(axis=1)[key_idx] > chroma.mean() else "minor"
            
            return {
                "tempo": int(tempo),
                "key": f"{key} {key_mode}",
                "duration": librosa.get_duration(y=y, sr=sr)
            }
        except Exception as e:
            print(f"Error extracting features from {audio_path}: {e}")
            return {"tempo": 120, "key": "C major", "duration": 180}

    def extract_metadata(self, audio_path: str) -> Dict:
        """Extract metadata from audio file"""
        try:
            audiofile = mutagen.File(audio_path)
            if audiofile is None:
                return {}
                
            metadata = {}
            # Common metadata fields
            if 'TIT2' in audiofile:  # Title
                metadata['title'] = str(audiofile['TIT2'])
            if 'TPE1' in audiofile:  # Artist
                metadata['artist'] = str(audiofile['TPE1'])
            if 'TALB' in audiofile:  # Album
                metadata['album'] = str(audiofile['TALB'])
            if 'TCON' in audiofile:  # Genre
                metadata['genre'] = str(audiofile['TCON'])
                
            return metadata
        except (ID3NoHeaderError, Exception) as e:
            print(f"Could not extract metadata from {audio_path}: {e}")
            return {}

    def generate_hindi_prompt_tags(self, audio_path: str, metadata: Dict = None, 
                                 manual_tags: List[str] = None) -> List[str]:
        """
        Generate prompt tags for Hindi songs
        
        Args:
            audio_path: Path to audio file
            metadata: Extracted metadata
            manual_tags: Optional manual tags to include
        """
        tags = []
        
        # Add manual tags if provided
        if manual_tags:
            tags.extend(manual_tags)
        
        # Extract audio features
        features = self.extract_audio_features(audio_path)
        
        # Add tempo
        tempo = features.get("tempo", 120)
        if tempo < 90:
            tags.append("slow tempo")
        elif tempo > 130:
            tags.append("fast tempo")
        else:
            tags.append("medium tempo")
        
        tags.append(f"{tempo} bpm")
        
        # Add key
        tags.append(features.get("key", "C major"))
        
        # Default Hindi characteristics if not specified
        if not any(genre in " ".join(tags).lower() for genre in self.hindi_genres):
            tags.append("bollywood")
        
        if not any(vocal in " ".join(tags).lower() for vocal in ["male vocal", "female vocal", "duet"]):
            tags.append("male vocal")  # Default, should be manually specified
        
        # Add some common instruments for Hindi songs
        default_instruments = ["tabla", "harmonium", "flute"]
        for instrument in default_instruments:
            if instrument not in " ".join(tags).lower():
                tags.append(instrument)
        
        return tags

    def create_sample_files(self, audio_file: str, lyrics: str = "", 
                          manual_tags: List[str] = None, base_filename: str = None):
        """
        Create the three required files for a single audio sample
        
        Args:
            audio_file: Path to the audio file
            lyrics: Hindi lyrics (in Devanagari or romanized)
            manual_tags: Manual prompt tags
            base_filename: Custom filename (without extension)
        """
        audio_path = Path(audio_file)
        
        if not audio_path.exists():
            print(f"Audio file not found: {audio_path}")
            return False
        
        # Generate base filename
        if base_filename:
            base_name = base_filename
        else:
            base_name = audio_path.stem
        
        # Copy audio file to data directory
        output_audio_path = self.output_data_dir / f"{base_name}.mp3"
        
        # Convert to MP3 if needed (you might need ffmpeg for this)
        if audio_path.suffix.lower() != '.mp3':
            print(f"Note: {audio_path} is not MP3. Consider converting to MP3 for compatibility.")
        
        # For now, just copy/rename the file
        import shutil
        shutil.copy2(audio_path, output_audio_path)
        
        # Generate prompt tags
        metadata = self.extract_metadata(str(audio_path))
        prompt_tags = self.generate_hindi_prompt_tags(str(audio_path), metadata, manual_tags)
        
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
                f.write("[Verse]\n(Add Hindi lyrics here)\n\n[Chorus]\n(Add chorus lyrics here)")
        
        print(f"Created sample files for: {base_name}")
        return True

    def create_dataset_from_directory(self, metadata_file: str = None):
        """
        Create dataset from a directory of audio files
        
        Args:
            metadata_file: Optional JSON file with metadata for each song
        """
        metadata_dict = {}
        if metadata_file and os.path.exists(metadata_file):
            with open(metadata_file, 'r', encoding='utf-8') as f:
                metadata_dict = json.load(f)
        
        audio_extensions = ['.mp3', '.wav', '.flac', '.m4a', '.aac']
        audio_files = []
        
        for ext in audio_extensions:
            audio_files.extend(self.raw_data_dir.glob(f"*{ext}"))
            audio_files.extend(self.raw_data_dir.glob(f"**/*{ext}"))
        
        print(f"Found {len(audio_files)} audio files")
        
        for i, audio_file in enumerate(audio_files):
            base_name = f"hindi_song_{i+1:03d}"
            
            # Get metadata for this file if available
            file_metadata = metadata_dict.get(audio_file.name, {})
            
            lyrics = file_metadata.get('lyrics', '')
            manual_tags = file_metadata.get('tags', [])
            
            self.create_sample_files(
                str(audio_file), 
                lyrics=lyrics, 
                manual_tags=manual_tags,
                base_filename=base_name
            )

    def validate_dataset(self) -> bool:
        """Validate that dataset is properly formatted"""
        mp3_files = list(self.output_data_dir.glob("*.mp3"))
        
        valid_count = 0
        for mp3_file in mp3_files:
            base_name = mp3_file.stem
            prompt_file = self.output_data_dir / f"{base_name}_prompt.txt"
            lyrics_file = self.output_data_dir / f"{base_name}_lyrics.txt"
            
            if prompt_file.exists() and lyrics_file.exists():
                valid_count += 1
            else:
                print(f"Missing files for: {base_name}")
        
        print(f"Valid samples: {valid_count}/{len(mp3_files)}")
        return valid_count == len(mp3_files)

    def create_metadata_template(self, output_file: str = "hindi_metadata_template.json"):
        """Create a template JSON file for manual metadata entry"""
        audio_extensions = ['.mp3', '.wav', '.flac', '.m4a', '.aac']
        audio_files = []
        
        for ext in audio_extensions:
            audio_files.extend(self.raw_data_dir.glob(f"*{ext}"))
        
        template = {}
        for audio_file in audio_files[:5]:  # Just first 5 as template
            template[audio_file.name] = {
                "lyrics": "[Verse]\n(Add Hindi lyrics here in Devanagari or romanized)\n\n[Chorus]\n(Add chorus here)",
                "tags": [
                    "bollywood",
                    "male vocal",  # or "female vocal", "duet"
                    "romantic",    # or other mood
                    "tabla",
                    "harmonium",
                    "medium tempo"
                ]
            }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(template, f, indent=2, ensure_ascii=False)
        
        print(f"Created metadata template: {output_file}")
        print("Fill in the lyrics and tags for each song, then use create_dataset_from_directory()")


# Example usage
def main():
    # Initialize dataset creator
    creator = HindiDatasetCreator(
        raw_data_dir="./raw_hindi_songs",  # Put your Hindi MP3s here
        output_data_dir="./hindi_training_data"
    )
    
    # Method 1: Create template for manual entry
    creator.create_metadata_template("hindi_songs_metadata.json")
    
    # Method 2: Create dataset from metadata file
    # creator.create_dataset_from_directory("hindi_songs_metadata.json")
    
    # Method 3: Create single sample manually
    # creator.create_sample_files(
    #     audio_file="./raw_hindi_songs/song1.mp3",
    #     lyrics="""[Verse]
    # तेरे प्यार में दीवाना हो गया
    # दिल मेरा आवारा हो गया
    # 
    # [Chorus]
    # इश्क़ ये कैसा है
    # दिल में बसा है""",
    #     manual_tags=[
    #         "bollywood", "romantic", "male vocal", "slow tempo",
    #         "tabla", "harmonium", "flute", "emotional", "hindi"
    #     ],
    #     base_filename="romantic_song_001"
    # )
    
    # Validate dataset
    # creator.validate_dataset()

if __name__ == "__main__":
    main()