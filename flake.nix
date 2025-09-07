{
  description = "nanoVLM - Simple Vision-Language Model Training";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-24.11";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachSystem [ "x86_64-linux" "aarch64-linux" ] (system:
      let
        pkgs = import nixpkgs {
          inherit system;
          config = {
            allowUnfree = true;  # For CUDA and other proprietary packages
          };
        };

        # Helper function to add packages to LD_LIBRARY_PATH
        add_to_ld_path = p: "export LD_LIBRARY_PATH=${p}/lib:$LD_LIBRARY_PATH";

        # Python version to use
        python = pkgs.python311;

        # CUDA packages
        cudaToolkit = pkgs.cudaPackages.cudatoolkit;
        cudnn = pkgs.cudaPackages.cudnn;
        nccl = pkgs.cudaPackages.nccl;

      in
      {
        devShells.default = pkgs.mkShell {
          buildInputs = with pkgs; [
            # Python and basic tools
            python
            python.pkgs.pip
            python.pkgs.virtualenv
            python.pkgs.wheel
            python.pkgs.setuptools

            # System dependencies
            git
            wget
            curl
            
            # Build dependencies
            gcc
            stdenv.cc.cc.lib
            zlib
            
            # Image processing
            libjpeg
            libpng
            
            # Optional: for development
            ripgrep
            fd
            
          ] ++ [
            cudaToolkit
            cudnn
            nccl
          ];

          shellHook = ''
            # Set up environment
            export PYTHONPATH=.

            # Set up LD_LIBRARY_PATH
            ${add_to_ld_path pkgs.stdenv.cc.cc.lib}
            ${add_to_ld_path pkgs.zlib}
            ${add_to_ld_path cudaToolkit}
            ${add_to_ld_path cudnn}
            ${add_to_ld_path nccl}

            # CUDA environment setup
            export CUDA_HOME=${cudaToolkit}
            export PATH=${cudaToolkit}/bin:$PATH

            # Create Python virtual environment if it doesn't exist
            if [ ! -d ".venv" ]; then
              echo "Creating Python virtual environment..."
              python3 -m venv .venv
            fi

            # Activate virtual environment
            source .venv/bin/activate

            # Upgrade pip
            pip install --upgrade pip wheel setuptools

            # Install PyTorch with CUDA support
            pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

            # Install core dependencies
            pip install numpy
            pip install pillow
            pip install datasets
            pip install huggingface-hub
            pip install transformers
            pip install tensorboard
            pip install accelerate  # For distributed training
            pip install einops  # For tensor operations
            pip install safetensors  # For model serialization
            pip install "modal>=0.60.0"  # For serverless training with mount support

            # Optional: Install lmms-eval for evaluation
            # Uncomment if you want to use evaluation features
            # pip install git+https://github.com/EvolvingLMMs-Lab/lmms-eval.git

            # Install in development mode if setup.py exists
            if [ -f "setup.py" ] || [ -f "pyproject.toml" ]; then
              pip install -e .
            fi

            # Set project root
            export PROJECT_ROOT=$(pwd)

            # Load .env file if it exists
            if [ -f ".env" ]; then
              set -a
              source .env
              set +a
            fi

            echo "nanoVLM development environment activated!"
            echo "Python: $(which python)"
            echo "Python version: $(python --version)"
            echo "CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"
            if python -c 'import torch; exit(0 if torch.cuda.is_available() else 1)' 2>/dev/null; then
              echo "CUDA device: $(python -c 'import torch; print(torch.cuda.get_device_name(0))')"
            fi
            
            echo ""
            echo "To train: python train.py"
            echo "To generate: python generate.py"
            echo "To view tensorboard: tensorboard --logdir=runs"
            echo ""
          '';

          # Environment variables
          NIXPKGS_ALLOW_UNFREE = "1";
        };
      }
    );
}