import modal

app = modal.App("nanovlm")
volume = modal.Volume.from_name("nanovlm-checkpoints", create_if_missing=True)
data_volume = modal.Volume.from_name("nanovlm-data", create_if_missing=True)
CHECKPOINT_PATH = "/checkpoints"
DATA_CACHE_PATH = "/data_cache"

# Modern image with local code included
image = (
    modal.Image.debian_slim()
    .pip_install([
        "torch", "torchvision", "numpy", "pillow", "datasets", 
        "huggingface-hub", "transformers", "tensorboard", 
        "accelerate", "einops", "safetensors"
    ])
    .env({"TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(".", remote_path="/app")  # Add local directory to container
)

@app.function(
    image=image,
    volumes={DATA_CACHE_PATH: data_volume},
    timeout=7200,  # 2 hours for download
    secrets=[modal.Secret.from_name("huggingface")]
)
def download_dataset(
    dataset_names: list = ["tqa", "vsr"],  # Download specific configs
    max_samples_per_config: int = 5000     # Limit per config to avoid 429s
):
    """Pre-download and cache dataset to avoid 429 errors during training"""
    import os
    import time
    from datasets import load_dataset, get_dataset_config_names
    
    os.environ["HF_DATASETS_CACHE"] = DATA_CACHE_PATH
    
    print(f"Downloading datasets: {dataset_names}")
    
    for dataset_name in dataset_names:
        try:
            print(f"Downloading {dataset_name}...")
            
            # Add delay between downloads to avoid rate limits
            time.sleep(2)
            
            ds = load_dataset(
                "HuggingFaceM4/the_cauldron", 
                dataset_name,
                cache_dir=DATA_CACHE_PATH
            )
            
            # Limit the size if specified
            if max_samples_per_config and len(ds['train']) > max_samples_per_config:
                ds['train'] = ds['train'].select(range(max_samples_per_config))
            
            print(f"Successfully downloaded {dataset_name}: {len(ds['train'])} samples")
            
            # Save processed version
            ds.save_to_disk(f"{DATA_CACHE_PATH}/{dataset_name}")
            
        except Exception as e:
            print(f"Failed to download {dataset_name}: {e}")
    
    data_volume.commit()
    print("Dataset download completed!")

@app.function(
    image=image,
    gpu="H100",
    volumes={CHECKPOINT_PATH: volume, DATA_CACHE_PATH: data_volume},
    timeout=86400,
    secrets=[modal.Secret.from_name("huggingface")]  # Use HF token for higher limits
)
def train_nanovlm(
    lr_mp: float = 0.00512,
    lr_backbones: float = 5e-5,
    batch_size: int = 8,
    max_training_steps: int = 100,
    compile_model: bool = False,
    log_tensorboard: bool = False,
    dataset_name: str = "tqa",  # Use a single smaller dataset
    data_cutoff: int = 1000     # Limit data size for testing
):
    """Train nanoVLM using your local code"""
    import sys
    import os
    
    # Set HuggingFace cache to use the data volume for faster loading
    os.environ["HF_DATASETS_CACHE"] = DATA_CACHE_PATH
    os.environ["HF_HOME"] = DATA_CACHE_PATH
    
    # Add local code to Python path
    sys.path.insert(0, "/app")
    
    # Import your modified modules
    from train import train
    import models.config as config
    
    # Configure training
    vlm_cfg = config.VLMConfig()
    train_cfg = config.TrainConfig()
    
    # Override parameters
    train_cfg.lr_mp = lr_mp
    train_cfg.lr_backbones = lr_backbones
    train_cfg.batch_size = batch_size
    train_cfg.max_training_steps = max_training_steps
    train_cfg.compile = compile_model
    train_cfg.log_tensorboard = log_tensorboard
    train_cfg.train_dataset_name = (dataset_name,)  # Use single dataset
    train_cfg.data_cutoff_idx = data_cutoff         # Limit data size
    
    # Set checkpoint path
    vlm_cfg.vlm_checkpoint_path = CHECKPOINT_PATH
    os.makedirs(vlm_cfg.vlm_checkpoint_path, exist_ok=True)
    
    print(f"Starting training with your local modifications")
    print(f"Steps: {max_training_steps}")
    print(f"Tensorboard logging: {log_tensorboard}")
    print(f"Checkpoints: {CHECKPOINT_PATH}")
    
    # Run your modified training
    train(train_cfg, vlm_cfg)
    
    # Save to volume
    volume.commit()
    print("Training completed!")

@app.function(
    image=image,
    gpu="H100:8",  # Multi-GPU
    volumes={CHECKPOINT_PATH: volume},
    timeout=86400
)
def train_multi_gpu(
    lr_mp: float = 0.00512,
    lr_backbones: float = 5e-5,
    batch_size: int = 4,
    max_training_steps: int = 5000,
    compile_model: bool = False,
    log_tensorboard: bool = True
):
    """Multi-GPU training with your local code"""
    import subprocess
    import os
    
    # Set distributed training env vars
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12355"
    os.environ["WORLD_SIZE"] = "8"
    
    # Use torch distributed launcher with your local train.py
    cmd = [
        "python", "-m", "torch.distributed.launch",
        "--nproc_per_node=8",
        "--master_port=12355",
        "/app/train.py",
        f"--lr_mp={lr_mp}",
        f"--lr_backbones={lr_backbones}",
        f"--compile={compile_model}",
        f"--vlm_checkpoint_path={CHECKPOINT_PATH}"
    ]
    
    if not log_tensorboard:
        cmd.append("--no_log_tensorboard")
    
    print(f"Multi-GPU training: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd="/app")
    
    if result.returncode == 0:
        volume.commit()
        print("Multi-GPU training completed!")
    else:
        raise Exception("Multi-GPU training failed")

@app.local_entrypoint()
def download_data(datasets: str = "tqa,vsr"):
    """Download and cache datasets first"""
    dataset_list = datasets.split(",")
    download_dataset.remote(dataset_names=dataset_list)

@app.local_entrypoint()
def train_single(
    lr_mp: float = 0.00512,
    lr_backbones: float = 5e-5,
    batch_size: int = 8,
    steps: int = 100,
    dataset: str = "tqa"  # Small dataset to avoid 429 errors
):
    """Single GPU training"""
    train_nanovlm.remote(
        lr_mp=lr_mp,
        lr_backbones=lr_backbones,
        batch_size=batch_size,
        max_training_steps=steps,
        dataset_name=dataset,
        data_cutoff=1000  # Reasonable size with HF token
    )

@app.local_entrypoint()
def train_multi(
    lr_mp: float = 0.00512,
    lr_backbones: float = 5e-5,
    batch_size: int = 4,
    steps: int = 5000
):
    """Multi-GPU training"""
    train_multi_gpu.remote(
        lr_mp=lr_mp,
        lr_backbones=lr_backbones,
        batch_size=batch_size,
        max_training_steps=steps
    )