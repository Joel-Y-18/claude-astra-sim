#!/bin/bash

# Setup script for Chakra trace generation from credible AI models
# This script installs all necessary dependencies and prepares the environment

set -e  # Exit on error

echo "========================================"
echo "Setting up Chakra Trace Generation Environment"
echo "========================================"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Get the directory of this script
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
ASTRA_SIM_ROOT="$(dirname "$(dirname "$SCRIPT_DIR")")"

echo -e "${GREEN}ASTRA-SIM root: $ASTRA_SIM_ROOT${NC}"

# Step 1: Create virtual environment
echo -e "\n${YELLOW}Step 1: Creating Python virtual environment...${NC}"
if [ ! -d "$SCRIPT_DIR/venv" ]; then
    python3 -m venv "$SCRIPT_DIR/venv"
    echo -e "${GREEN}✓ Virtual environment created${NC}"
else
    echo -e "${YELLOW}Virtual environment already exists${NC}"
fi

# Activate virtual environment
source "$SCRIPT_DIR/venv/bin/activate"

# Step 2: Upgrade pip
echo -e "\n${YELLOW}Step 2: Upgrading pip...${NC}"
pip install --upgrade pip

# Step 3: Install PyTorch (with CUDA support if available)
echo -e "\n${YELLOW}Step 3: Installing PyTorch...${NC}"
if command -v nvidia-smi &> /dev/null; then
    echo "CUDA detected, installing PyTorch with CUDA support..."
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
else
    echo "No CUDA detected, installing CPU-only PyTorch..."
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
fi

# Step 4: Install requirements
echo -e "\n${YELLOW}Step 4: Installing Python dependencies...${NC}"
pip install -r "$SCRIPT_DIR/requirements.txt"

# Step 5: Install PARAM (required for Chakra)
echo -e "\n${YELLOW}Step 5: Installing PARAM...${NC}"
if [ ! -d "$SCRIPT_DIR/param" ]; then
    git clone https://github.com/facebookresearch/param.git "$SCRIPT_DIR/param"
    cd "$SCRIPT_DIR/param/et_replay"
    git checkout 7b19f586dd8b267333114992833a0d7e0d601630
    pip install .
    cd "$SCRIPT_DIR"
    echo -e "${GREEN}✓ PARAM installed${NC}"
else
    echo -e "${YELLOW}PARAM already installed${NC}"
fi

# Step 6: Install Holistic Trace Analysis
echo -e "\n${YELLOW}Step 6: Installing Holistic Trace Analysis...${NC}"
if [ ! -d "$SCRIPT_DIR/HolisticTraceAnalysis" ]; then
    git clone https://github.com/facebookresearch/HolisticTraceAnalysis.git "$SCRIPT_DIR/HolisticTraceAnalysis"
    cd "$SCRIPT_DIR/HolisticTraceAnalysis"
    git checkout d731cc2e2249976c97129d409a83bd53d93051f6
    git submodule update --init
    pip install -r requirements.txt
    pip install -e .
    cd "$SCRIPT_DIR"
    echo -e "${GREEN}✓ Holistic Trace Analysis installed${NC}"
else
    echo -e "${YELLOW}Holistic Trace Analysis already installed${NC}"
fi

# Step 7: Install Chakra
echo -e "\n${YELLOW}Step 7: Installing Chakra...${NC}"
cd "$ASTRA_SIM_ROOT/extern/graph_frontend/chakra"
pip install -e .
cd "$SCRIPT_DIR"
echo -e "${GREEN}✓ Chakra installed${NC}"

# Step 8: Download model weights (optional, with size warning)
echo -e "\n${YELLOW}Step 8: Model weights setup...${NC}"
echo -e "${YELLOW}Note: Model weights will be downloaded on first use.${NC}"
echo -e "${YELLOW}This may require several GB of disk space.${NC}"

# Step 9: Create necessary directories
echo -e "\n${YELLOW}Step 9: Creating necessary directories...${NC}"
mkdir -p "$SCRIPT_DIR/traces"
mkdir -p "$SCRIPT_DIR/outputs"
mkdir -p "$SCRIPT_DIR/models"
echo -e "${GREEN}✓ Directories created${NC}"

# Step 10: Make scripts executable
echo -e "\n${YELLOW}Step 10: Making scripts executable...${NC}"
chmod +x "$SCRIPT_DIR/chakra_trace_collector.py"
chmod +x "$SCRIPT_DIR/run_trace_pipeline.py"
chmod +x "$SCRIPT_DIR/run_examples.sh"
echo -e "${GREEN}✓ Scripts are now executable${NC}"

# Print environment activation instructions
echo -e "\n${GREEN}========================================"
echo -e "Setup Complete!"
echo -e "========================================${NC}"
echo ""
echo "To activate the environment in the future, run:"
echo -e "${YELLOW}source $SCRIPT_DIR/venv/bin/activate${NC}"
echo ""
echo "To collect traces from a model, run:"
echo -e "${YELLOW}python $SCRIPT_DIR/chakra_trace_collector.py --model bert-base${NC}"
echo ""
echo "To run the full pipeline, use:"
echo -e "${YELLOW}python $SCRIPT_DIR/run_trace_pipeline.py --model bert-base${NC}"
echo ""
echo "Available models:"
echo "  - bert-base     : BERT base model (110M params)"
echo "  - gpt2-medium   : GPT-2 medium (355M params)"
echo "  - t5-base       : T5 base model (220M params)"
echo "  - vit-base      : Vision Transformer base (86M params)"
echo "  - resnet50      : ResNet-50 (25M params)"
echo "  - efficientnet-b0: EfficientNet-B0 (5.3M params)"
echo ""
echo -e "${GREEN}Happy tracing!${NC}"
