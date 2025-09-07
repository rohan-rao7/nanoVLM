# nanoVLM on Modal

This guide shows how to run nanoVLM training and inference on [Modal](https://modal.com), a serverless cloud platform optimized for ML workloads.

## Setup

1. **Install Modal**:
   ```bash
   pip install modal
   ```

2. **Authenticate**:
   ```bash
   modal setup
   ```

3. **Setup secrets** (optional, for wandb and HuggingFace):
   ```bash
   modal secret create wandb WANDB_API_KEY=your_key_here
   modal secret create huggingface HF_TOKEN=your_token_here
   ```

## Training on Modal

### Setup the codebase
First, setup the nanoVLM codebase in Modal's persistent storage:

```bash
modal run modal_train.py::setup
```

### Single GPU Training
Train on a single H100 GPU:

```bash
modal run modal_train.py::train_single_gpu \
    --lr-mp 0.00512 \
    --lr-backbones 5e-5 \
    --batch-size 8 \
    --steps 5000
```

### Multi-GPU Training  
Train on 8 H100 GPUs with distributed training:

```bash
modal run modal_train.py::train_multi_gpu \
    --lr-mp 0.00512 \
    --lr-backbones 5e-5 \
    --batch-size 4 \
    --steps 5000
```

### Custom Training Configuration
You can also call the training function directly with custom parameters:

```python
import modal

app = modal.lookup("nanovlm-training", "main")

# Launch training with custom config
app.train_nanovlm.remote(
    lr_mp=0.01,
    lr_backbones=1e-4,
    batch_size=16,
    max_training_steps=10000,
    compile_model=True,
    dataset_cutoff=100000  # Train on subset
)
```

## Serving and Inference

### Deploy HTTP API
Deploy nanoVLM as a serverless HTTP API:

```bash
modal deploy modal_serve.py
```

This creates endpoints:
- `POST /api_generate` - Generate text from images
- `GET /health` - Health check

### Test Generation Locally
Test the model serving setup:

```bash
modal run modal_serve.py::test_serving
```

### Programmatic Inference
Use the model programmatically:

```python
import modal
import base64

app = modal.lookup("nanovlm-serve", "main")

# Load image as base64
with open("image.jpg", "rb") as f:
    img_b64 = base64.b64encode(f.read()).decode()

# Generate text
model = app.NanoVLMModel()
results = model.generate.remote(
    image_b64=img_b64,
    prompt="Describe this image",
    max_new_tokens=50,
    num_generations=3
)
print(results)
```

### Batch Processing
Process multiple images at once:

```python
import modal

app = modal.lookup("nanovlm-serve", "main")

images_b64 = [img1_b64, img2_b64, img3_b64]  # List of base64 images
prompts = ["What is this?", "Describe the scene", "What colors do you see?"]

results = app.batch_generate.remote(
    images_b64=images_b64,
    prompts=prompts,
    max_new_tokens=30
)
```

## Key Features

### GPU Access
- **Training**: Uses H100 GPUs (1-8 GPUs) for optimal training performance  
- **Inference**: Uses L40S GPUs for cost-effective inference
- **Auto-scaling**: Containers spin up/down automatically based on demand

### Storage
- **Persistent Volume**: Training checkpoints and model weights stored in Modal volumes
- **Auto-commit**: Checkpoints automatically saved and persisted

### Distributed Training
- **Multi-GPU**: Native support for distributed training across multiple GPUs
- **DDP**: Uses PyTorch DistributedDataParallel for efficient multi-GPU training
- **Gradient Accumulation**: Configurable gradient accumulation for large effective batch sizes

### Serving Options
1. **HTTP API**: RESTful API for production use
2. **Programmatic**: Direct function calls from Python
3. **Batch Processing**: Efficient processing of multiple images
4. **Auto-scaling**: Serverless scaling based on request volume

## Configuration

### Training Configuration
Key training parameters you can customize:

- `lr_mp`: Learning rate for modality projection layer
- `lr_backbones`: Learning rate for vision/language backbones  
- `batch_size`: Per-GPU batch size
- `max_training_steps`: Total training steps
- `compile_model`: Enable torch.compile optimization
- `dataset_cutoff`: Limit dataset size for testing

### Inference Configuration  
Key inference parameters:

- `max_new_tokens`: Maximum tokens to generate
- `num_generations`: Number of responses per request
- `temperature`: Sampling temperature
- `checkpoint_path`: Use custom trained checkpoint

## Cost Optimization

1. **GPU Selection**: Use L40S for inference (cheaper than H100/A100)
2. **Container Reuse**: Containers stay warm between requests
3. **Batch Processing**: Process multiple images in single container
4. **Auto-scaling**: Pay only when processing requests

## Monitoring

- **Logs**: All training/inference logs available in Modal dashboard
- **Metrics**: WandB integration for training metrics
- **Health Checks**: Built-in endpoints for monitoring service health

## Example Workflow

Complete end-to-end workflow:

```bash
# 1. Setup
modal run modal_train.py::setup

# 2. Train model  
modal run modal_train.py::train_single_gpu --steps 1000

# 3. Deploy for serving
modal deploy modal_serve.py  

# 4. Test inference
modal run modal_serve.py::test_serving
```

This setup provides a complete MLOps pipeline for nanoVLM with minimal infrastructure management!