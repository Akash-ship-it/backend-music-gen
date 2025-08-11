import base64
from typing import List
import uuid
import modal
import os

from pydantic import BaseModel
import requests

# Import prompts (you'll need to create these for Hindi)
from prompts import HINDI_LYRICS_GENERATOR_PROMPT, HINDI_PROMPT_GENERATOR_PROMPT

app = modal.App("hindi-music-generator")

# Updated image with Hindi language support
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "fonts-noto", "fonts-noto-cjk")  # Added Hindi font support
    .pip_install_from_requirements("requirements.txt")
    .pip_install("indic-transliteration", "devanagari-toolkit")  # Hindi text processing
    .run_commands([
        "git clone https://github.com/ace-step/ACE-Step.git /tmp/ACE-Step", 
        "cd /tmp/ACE-Step && pip install ."
    ])
    .env({"HF_HOME": "/.cache/huggingface"})
    .add_local_python_source("prompts")
)

model_volume = modal.Volume.from_name("ace-step-models", create_if_missing=True)
hindi_checkpoint_volume = modal.Volume.from_name("hindi-checkpoints", create_if_missing=True)
hf_volume = modal.Volume.from_name("qwen-hf-cache", create_if_missing=True)

music_gen_secrets = modal.Secret.from_name("music-gen-secret")


class AudioGenerationBase(BaseModel):
    audio_duration: float = 180.0
    seed: int = -1
    guidance_scale: float = 15.0
    infer_step: int = 60
    instrumental: bool = False
    language: str = "hindi"  # New field for language selection


class GenerateFromDescriptionRequest(AudioGenerationBase):
    full_described_song: str


class GenerateWithCustomLyricsRequest(AudioGenerationBase):
    prompt: str
    lyrics: str


class GenerateWithDescribedLyricsRequest(AudioGenerationBase):
    prompt: str
    described_lyrics: str


class GenerateHindiBollywoodRequest(AudioGenerationBase):
    """New request type specifically for Bollywood/Hindi songs"""
    song_theme: str  # romantic, sad, dance, devotional, etc.
    singer_gender: str = "male"  # male, female, duet
    tempo: str = "medium"  # slow, medium, fast
    instruments: List[str] = ["tabla", "harmonium", "flute"]
    mood: str = "romantic"


class GenerateMusicResponseCloudinary(BaseModel):
    cloudinary_url: str
    cover_image_cloudinary_url: str
    categories: List[str]
    language: str = "hindi"


class GenerateMusicResponse(BaseModel):
    audio_data: str


@app.cls(
    image=image,
    gpu="L40S",
    volumes={
        "/models": model_volume, 
        "/hindi_models": hindi_checkpoint_volume,
        "/.cache/huggingface": hf_volume
    },
    secrets=[music_gen_secrets],
    scaledown_window=15
)
class HindiMusicGenServer:
    @modal.enter()
    def load_models(self):
        from acestep.pipeline_ace_step import ACEStepPipeline
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from diffusers import AutoPipelineForText2Image
        import torch
        import os

        # Load Hindi fine-tuned model if available, otherwise fallback to original
        hindi_model_path = "/hindi_models/hindi_bollywood_lora"
        if os.path.exists(hindi_model_path):
            print("Loading Hindi fine-tuned ACE-Step model...")
            self.hindi_music_model = ACEStepPipeline(
                checkpoint_dir=hindi_model_path,
                dtype="bfloat16",
                torch_compile=False,
                cpu_offload=False,
                overlapped_decode=False
            )
        else:
            print("Hindi model not found, using original model...")
            self.hindi_music_model = None

        # Original English model
        self.music_model = ACEStepPipeline(
            checkpoint_dir="/models",
            dtype="bfloat16",
            torch_compile=False,
            cpu_offload=False,
            overlapped_decode=False
        )

        # Large Language Model for Hindi text generation
        model_id = "Qwen/Qwen2-7B-Instruct"
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.llm_model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype="auto",
            device_map="auto",
            cache_dir="/.cache/huggingface"
        )

        # Image generation model
        self.image_pipe = AutoPipelineForText2Image.from_pretrained(
            "stabilityai/sdxl-turbo", 
            torch_dtype=torch.float16, 
            variant="fp16", 
            cache_dir="/.cache/huggingface"
        )
        self.image_pipe.to("cuda")

    def prompt_qwen(self, question: str):
        """Generate text using Qwen LLM"""
        messages = [{"role": "user", "content": question}]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.llm_model.device)

        generated_ids = self.llm_model.generate(
            model_inputs.input_ids, max_new_tokens=512
        )
        generated_ids = [
            output_ids[len(input_ids):] 
            for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]

        response = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return response

    def generate_hindi_prompt(self, description: str, instruments: List[str] = None, 
                            tempo: str = "medium", singer_gender: str = "male") -> str:
        """Generate Hindi-specific audio prompt"""
        
        # Base Hindi characteristics
        hindi_elements = ["bollywood", singer_gender + " vocal"]
        
        # Add instruments
        if instruments:
            hindi_elements.extend(instruments)
        else:
            hindi_elements.extend(["tabla", "harmonium", "flute"])
        
        # Add tempo
        hindi_elements.append(f"{tempo} tempo")
        
        # Use LLM to enhance the prompt
        full_prompt = HINDI_PROMPT_GENERATOR_PROMPT.format(
            user_prompt=description,
            instruments=", ".join(instruments or ["tabla", "harmonium"]),
            tempo=tempo,
            gender=singer_gender
        )
        
        enhanced_prompt = self.prompt_qwen(full_prompt)
        
        # Combine with base elements
        final_prompt = ", ".join(hindi_elements) + ", " + enhanced_prompt
        return final_prompt

    def generate_hindi_lyrics(self, theme: str, mood: str = "romantic") -> str:
        """Generate Hindi/Bollywood lyrics"""
        full_prompt = HINDI_LYRICS_GENERATOR_PROMPT.format(
            theme=theme,
            mood=mood
        )
        
        lyrics = self.prompt_qwen(full_prompt)
        return lyrics

    def generate_hindi_categories(self, description: str) -> List[str]:
        """Generate categories for Hindi songs"""
        prompt = f"""Based on the following Hindi/Bollywood song description, list 3-5 relevant categories as a comma-separated list. 
        Focus on Indian music genres and moods. Examples: Bollywood, Romantic, Classical Indian, Sufi, Bhangra, Devotional.
        Description: '{description}'"""
        
        response_text = self.prompt_qwen(prompt)
        categories = [cat.strip() for cat in response_text.split(",") if cat.strip()]
        
        # Ensure "Hindi" is always included
        if "Hindi" not in categories and "hindi" not in [c.lower() for c in categories]:
            categories.append("Hindi")
            
        return categories

    def generate_and_upload_hindi_song(
            self,
            prompt: str,
            lyrics: str,
            instrumental: bool,
            audio_duration: float,
            infer_step: int,
            guidance_scale: float,
            seed: int,
            description_for_categorization: str,
            use_hindi_model: bool = True
    ) -> GenerateMusicResponseCloudinary:
        """Generate Hindi song using fine-tuned model if available"""
        
        final_lyrics = "[instrumental]" if instrumental else lyrics
        print(f"Generated Hindi lyrics: \n{final_lyrics}")
        print(f"Hindi prompt: \n{prompt}")

        import cloudinary
        import cloudinary.uploader
        
        # Configure Cloudinary
        cloudinary.config(
            cloud_name=os.environ["CLOUDINARY_CLOUD_NAME"],
            api_key=os.environ["CLOUDINARY_API_KEY"],
            api_secret=os.environ["CLOUDINARY_API_SECRET"]
        )

        output_dir = "/tmp/outputs"
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f"hindi_song_{uuid.uuid4()}.wav")

        # Use Hindi fine-tuned model if available and requested
        model_to_use = self.music_model
        if use_hindi_model and self.hindi_music_model is not None:
            print("Using Hindi fine-tuned model...")
            model_to_use = self.hindi_music_model
        else:
            print("Using original model for Hindi generation...")

        # Generate the audio
        model_to_use(
            prompt=prompt,
            lyrics=final_lyrics,
            audio_duration=audio_duration,
            infer_step=infer_step,
            guidance_scale=guidance_scale,
            save_path=output_path,
            manual_seeds=str(seed)
        )

        # Upload audio to Cloudinary
        audio_upload_result = cloudinary.uploader.upload(
            output_path,
            resource_type="auto",
            folder="hindi_music_generation"
        )
        audio_cloudinary_url = audio_upload_result["secure_url"]
        os.remove(output_path)

        # Generate Bollywood-style thumbnail
        thumbnail_prompt = f"Bollywood movie poster, {prompt}, colorful, dramatic, Indian cinema style"
        image = self.image_pipe(
            prompt=thumbnail_prompt, 
            num_inference_steps=2, 
            guidance_scale=0.0
        ).images[0]

        image_output_path = os.path.join(output_dir, f"hindi_cover_{uuid.uuid4()}.png")
        image.save(image_output_path)

        # Upload image to Cloudinary
        image_upload_result = cloudinary.uploader.upload(
            image_output_path,
            folder="hindi_music_covers"
        )
        image_cloudinary_url = image_upload_result["secure_url"]
        os.remove(image_output_path)

        # Generate Hindi-specific categories
        categories = self.generate_hindi_categories(description_for_categorization)

        return GenerateMusicResponseCloudinary(
            cloudinary_url=audio_cloudinary_url,
            cover_image_cloudinary_url=image_cloudinary_url,
            categories=categories,
            language="hindi"
        )

    @modal.fastapi_endpoint(method="POST")
    def generate_bollywood_song(self, request: GenerateHindiBollywoodRequest) -> GenerateMusicResponseCloudinary:
        """Dedicated endpoint for generating Bollywood/Hindi songs"""
        
        # Generate Hindi-specific prompt
        prompt = self.generate_hindi_prompt(
            description=request.song_theme,
            instruments=request.instruments,
            tempo=request.tempo,
            singer_gender=request.singer_gender
        )
        
        # Generate lyrics if not instrumental
        lyrics = ""
        if not request.instrumental:
            lyrics = self.generate_hindi_lyrics(
                theme=request.song_theme,
                mood=request.mood
            )
        
        return self.generate_and_upload_hindi_song(
            prompt=prompt,
            lyrics=lyrics,
            description_for_categorization=f"{request.song_theme} {request.mood} Bollywood song",
            use_hindi_model=True,
            **request.model_dump(exclude={
                "song_theme", "singer_gender", "tempo", 
                "instruments", "mood", "language"
            })
        )

    @modal.fastapi_endpoint(method="POST")
    def generate_from_description(self, request: GenerateFromDescriptionRequest) -> GenerateMusicResponseCloudinary:
        """Generate from description - now language-aware"""
        
        if request.language.lower() == "hindi":
            # Use Hindi-specific generation
            prompt = self.generate_hindi_prompt(request.full_described_song)
            lyrics = ""
            if not request.instrumental:
                lyrics = self.generate_hindi_lyrics(request.full_described_song)
            
            return self.generate_and_upload_hindi_song(
                prompt=prompt,
                lyrics=lyrics,
                description_for_categorization=request.full_described_song,
                use_hindi_model=True,
                **request.model_dump(exclude={"full_described_song", "language"})
            )
        else:
            # Original English generation logic
            from prompts import LYRICS_GENERATOR_PROMPT, PROMPT_GENERATOR_PROMPT
            prompt = self.prompt_qwen(PROMPT_GENERATOR_PROMPT.format(user_prompt=request.full_described_song))
            lyrics = ""
            if not request.instrumental:
                lyrics = self.prompt_qwen(LYRICS_GENERATOR_PROMPT.format(description=request.full_described_song))
            
            return self.generate_and_upload_to_cloudinary(
                prompt=prompt,
                lyrics=lyrics,
                description_for_categorization=request.full_described_song,
                **request.model_dump(exclude={"full_described_song", "language"})
            )

    @modal.fastapi_endpoint(method="POST")
    def generate_with_lyrics(self, request: GenerateWithCustomLyricsRequest) -> GenerateMusicResponseCloudinary:
        """Generate with custom lyrics - language-aware"""
        
        if request.language.lower() == "hindi":
            return self.generate_and_upload_hindi_song(
                prompt=request.prompt,
                lyrics=request.lyrics,
                description_for_categorization=request.prompt,
                use_hindi_model=True,
                **request.model_dump(exclude={"prompt", "lyrics", "language"})
            )
        else:
            # Original logic for English
            return self.generate_and_upload_to_cloudinary(
                prompt=request.prompt,
                lyrics=request.lyrics,
                description_for_categorization=request.prompt,
                **request.model_dump(exclude={"prompt", "lyrics", "language"})
            )

    # Keep original methods for backward compatibility
    def generate_and_upload_to_cloudinary(self, *args, **kwargs):
        """Original method for English songs"""
        # Implementation same as your original code
        pass


@app.local_entrypoint()
def test_hindi_generation():
    """Test Hindi song generation"""
    server = HindiMusicGenServer()
    
    # Test Bollywood song generation
    test_request = GenerateHindiBollywoodRequest(
        song_theme="romantic love story between two college students",
        singer_gender="male",
        tempo="medium",
        instruments=["tabla", "harmonium", "flute", "sitar"],
        mood="romantic",
        audio_duration=120,
        guidance_scale=15.0
    )
    
    endpoint_url = server.generate_bollywood_song.get_web_url()
    response = requests.post(endpoint_url, json=test_request.model_dump())
    response.raise_for_status()
    
    result = GenerateMusicResponseCloudinary(**response.json())
    print(f"Hindi song generated successfully!")
    print(f"Audio URL: {result.cloudinary_url}")
    print(f"Cover URL: {result.cover_image_cloudinary_url}")
    print(f"Categories: {result.categories}")