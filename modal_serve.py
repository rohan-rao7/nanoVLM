import modal
from typing import Optional, List
import base64
import io

app = modal.App("nanovlm-serve")

# Volume for model storage
volume = modal.Volume.from_name("nanovlm-data", create_if_missing=True)
VOLUME_PATH = "/data"

# Container image for serving
image = (
    modal.Image.debian_slim()
    .pip_install([
        "torch", 
        "torchvision",
        "pillow",
        "transformers",
        "huggingface-hub",
        "fastapi",
        "pydantic"
    ])
    .env({"TOKENIZERS_PARALLELISM": "false"})
)

@app.cls(
    image=image,
    gpu="L40S",  # Good for inference
    volumes={VOLUME_PATH: volume},
    secrets=[modal.Secret.from_name("huggingface")],
    container_idle_timeout=300,  # Keep warm for 5 minutes
    allow_concurrent_inputs=10,
    timeout=120
)
class NanoVLMModel:
    """Serverless nanoVLM model serving class"""
    
    def __init__(
        self, 
        model_path: str = "lusxvr/nanoVLM-450M",
        checkpoint_path: Optional[str] = None
    ):
        self.model_path = model_path
        self.checkpoint_path = checkpoint_path
        
    @modal.enter()
    def load_model(self):
        """Load the model when container starts"""
        import sys
        import torch
        sys.path.append(f"{VOLUME_PATH}/nanoVLM")
        
        from models.vision_language_model import VisionLanguageModel
        from data.processors import get_tokenizer, get_image_processor
        
        print("Loading nanoVLM model...")
        
        # Load model from checkpoint or HF
        if self.checkpoint_path:
            model_source = f"{VOLUME_PATH}/{self.checkpoint_path}"
            print(f"Loading from checkpoint: {model_source}")
        else:
            model_source = self.model_path
            print(f"Loading from HuggingFace: {model_source}")
            
        self.model = VisionLanguageModel.from_pretrained(model_source)
        
        # Setup device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        self.model.to(self.device)
        self.model.eval()
        
        # Setup processors
        self.tokenizer = get_tokenizer(
            self.model.cfg.lm_tokenizer, 
            self.model.cfg.vlm_extra_tokens
        )
        self.image_processor = get_image_processor(
            self.model.cfg.max_img_size, 
            self.model.cfg.vit_img_size
        )
        
        print("Model loaded successfully!")
    
    @modal.method()
    def generate(
        self,
        image_b64: str,
        prompt: str,
        max_new_tokens: int = 50,
        num_generations: int = 1,
        temperature: float = 0.7
    ) -> List[str]:
        """Generate text from base64 encoded image"""
        import torch
        from PIL import Image
        
        # Decode image from base64
        image_data = base64.b64decode(image_b64)
        image = Image.open(io.BytesIO(image_data)).convert("RGB")
        
        # Process image
        processed_image, splitted_count = self.image_processor(image)
        vit_patch_size = splitted_count[0] * splitted_count[1]
        
        # Create input tokens
        content = (
            self.tokenizer.image_token * 
            self.model.cfg.mp_image_token_length * 
            vit_patch_size + 
            prompt
        )
        messages = [{"role": "user", "content": content}]
        encoded_prompt = self.tokenizer.apply_chat_template(
            [messages], 
            tokenize=True, 
            add_generation_prompt=True
        )
        
        tokens = torch.tensor(encoded_prompt).to(self.device)
        img_t = processed_image.to(self.device)
        
        # Generate responses
        results = []
        with torch.no_grad():
            for _ in range(num_generations):
                gen = self.model.generate(
                    tokens, 
                    img_t, 
                    max_new_tokens=max_new_tokens,
                    temperature=temperature
                )
                out = self.tokenizer.batch_decode(gen, skip_special_tokens=True)[0]
                results.append(out)
        
        return results
    
    @modal.method()
    def health_check(self) -> dict:
        """Health check endpoint"""
        return {
            "status": "healthy",
            "model": self.model_path,
            "device": str(self.device),
            "model_params": sum(p.numel() for p in self.model.parameters())
        }


@app.function(
    image=image.pip_install("fastapi"),
    volumes={VOLUME_PATH: volume}
)
@modal.web_endpoint(method="POST", docs=True)
def api_generate(item: dict):
    """HTTP API endpoint for generation
    
    Expected JSON format:
    {
        "image": "base64_encoded_image_string",
        "prompt": "What is this?",
        "max_new_tokens": 50,
        "num_generations": 1,
        "temperature": 0.7
    }
    """
    model = NanoVLMModel()
    
    return model.generate.remote(
        image_b64=item["image"],
        prompt=item["prompt"],
        max_new_tokens=item.get("max_new_tokens", 50),
        num_generations=item.get("num_generations", 1),
        temperature=item.get("temperature", 0.7)
    )


@app.function(image=image, volumes={VOLUME_PATH: volume})
@modal.web_endpoint(method="GET")
def health():
    """Health check endpoint"""
    model = NanoVLMModel()
    return model.health_check.remote()


# Batch processing function
@app.function(
    image=image,
    gpu="L40S",
    volumes={VOLUME_PATH: volume},
    timeout=3600
)
def batch_generate(
    images_b64: List[str],
    prompts: List[str],
    max_new_tokens: int = 50,
    checkpoint_path: Optional[str] = None
) -> List[List[str]]:
    """Process multiple images in batch"""
    model = NanoVLMModel(checkpoint_path=checkpoint_path)
    model.load_model()
    
    results = []
    for img_b64, prompt in zip(images_b64, prompts):
        outputs = model.generate(
            image_b64=img_b64,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            num_generations=1
        )
        results.append(outputs)
    
    return results


# Local testing functions
@app.local_entrypoint()
def test_serving():
    """Test the serving setup locally"""
    import base64
    
    # Load test image
    with open("assets/image.png", "rb") as f:
        img_data = f.read()
        img_b64 = base64.b64encode(img_data).decode()
    
    model = NanoVLMModel()
    
    # Test generation
    results = model.generate.remote(
        image_b64=img_b64,
        prompt="What is this?",
        max_new_tokens=30,
        num_generations=2
    )
    
    print("Generation results:")
    for i, result in enumerate(results):
        print(f"{i+1}: {result}")
        
    return results

@app.local_entrypoint()
def deploy_api():
    """Deploy the HTTP API"""
    print("Deploying nanoVLM API...")
    print("API endpoints will be available at:")
    print("- POST /api_generate - Generate text from image")  
    print("- GET /health - Health check")
    print("API docs available at the /docs endpoint")