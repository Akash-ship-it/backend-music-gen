import modal
from pathlib import Path
import os
import shutil

app = modal.App("upload-hindi-data")
dataset_volume = modal.Volume.from_name("hindi-dataset", create_if_missing=True)

@app.function(volumes={"/dataset": dataset_volume})
def upload_hindi_dataset():
    # Create directories
    os.makedirs("/dataset/raw_hindi_songs", exist_ok=True)
    
    # Upload raw songs
    local_songs = Path("../data_preparation/raw_hindi_songs")
    for song_file in local_songs.glob("*.mp3"):
        shutil.copy2(song_file, f"/dataset/raw_hindi_songs/{song_file.name}")
    
    # Upload metadata
    shutil.copy2("../data_preparation/hindi_songs_metadata.json", "/dataset/hindi_songs_metadata.json")
    
    print("✅ Dataset uploaded to Modal volume")

if __name__ == "__main__":
    upload_hindi_dataset.remote()