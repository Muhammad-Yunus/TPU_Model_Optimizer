#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# TPU Model Optimizer — Full WSL2 (Ubuntu) Setup Script
# Installs: Node.js 22, App Dependencies, Docker + sophgo/tpuc_dev (TPU-MLIR),
#           Milk-V Duo TDL-SDK (duo-tdl-examples & duo-examples), and SSH tools.
# ==============================================================================

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SDK_DIR="${HOME}/milkv-sdk"
DUO_IP="${DUO_IP:-192.168.42.1}"

BLUE='\033[0;34m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

log()  { echo -e "${BLUE}[SETUP]${NC} $*"; }
ok()   { echo -e "${GREEN}[OK]${NC} $*"; }
warn() { echo -e "${YELLOW}[WARN]${NC} $*"; }

if ! command -v apt-get >/dev/null 2>&1; then
  echo "This script targets Ubuntu/Debian on WSL2 (apt-get required)."
  exit 1
fi

log "1/6 Installing WSL2 base build & SSH dependencies..."
sudo apt-get update -y
sudo apt-get install -y \
  curl wget git unzip zip make cmake build-essential pkg-config \
  ca-certificates gnupg lsb-release openssh-client \
  python3 python3-pip python3-venv ffmpeg

log "2/6 Checking Node.js (>= 20 required)..."
NEED_NODE=0
if ! command -v node >/dev/null 2>&1; then
  NEED_NODE=1
else
  NODE_MAJOR="$(node -v | sed 's/v\([0-9]*\).*/\1/')"
  if [ "${NODE_MAJOR}" -lt 20 ]; then
    NEED_NODE=1
  fi
fi

if [ "${NEED_NODE}" -eq 1 ]; then
  log "Installing Node.js 22.x LTS..."
  curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash -
  sudo apt-get install -y nodejs
fi
ok "Node.js $(node -v) & npm $(npm -v)"

log "3/6 Installing TPU Model Optimizer npm packages & .env..."
cd "${REPO_DIR}"
npm install
if [ ! -f .env ] && [ -f .env.example ]; then
  cp .env.example .env
  warn "Created .env from .env.example — set GEMINI_API_KEY inside .env if you want AI Design Assistant."
fi
ok "App dependencies installed in ${REPO_DIR}"

log "4/6 Setting up Docker & Sophon TPU-MLIR image (sophgo/tpuc_dev:latest)..."
if ! command -v docker >/dev/null 2>&1; then
  log "Docker CLI not found in WSL2; installing docker.io..."
  sudo apt-get install -y docker.io
  sudo usermod -aG docker "${USER}" || true
  sudo service docker start || true
fi

if docker info >/dev/null 2>&1; then
  log "Pulling official Sophon TPU-MLIR container (sophgo/tpuc_dev:latest)..."
  docker pull sophgo/tpuc_dev:latest
  ok "Docker & sophgo/tpuc_dev:latest ready"
else
  warn "Docker daemon is not running yet. If using Docker Desktop, enable WSL2 integration in Docker Desktop Settings, or run 'sudo service docker start' and pull: docker pull sophgo/tpuc_dev:latest"
fi

log "5/6 Installing Milk-V Duo TDL-SDK & Cross-Compile Repositories into ${SDK_DIR}..."
mkdir -p "${SDK_DIR}"

if [ ! -d "${SDK_DIR}/duo-tdl-examples/.git" ]; then
  git clone --depth 1 https://github.com/milkv-duo/duo-tdl-examples.git "${SDK_DIR}/duo-tdl-examples"
else
  log "Updating existing duo-tdl-examples..."
  git -C "${SDK_DIR}/duo-tdl-examples" pull --ff-only || true
fi

if [ ! -d "${SDK_DIR}/duo-examples/.git" ]; then
  git clone --depth 1 https://github.com/milkv-duo/duo-examples.git "${SDK_DIR}/duo-examples"
else
  log "Updating existing duo-examples..."
  git -C "${SDK_DIR}/duo-examples" pull --ff-only || true
fi
ok "Milk-V Duo SDK repos ready at ${SDK_DIR}"

log "6/6 Checking Milk-V Duo S SSH reachability (${DUO_IP})..."
if ping -c 1 -W 1 "${DUO_IP}" >/dev/null 2>&1; then
  ok "Milk-V Duo S (${DUO_IP}) is reachable from WSL2!"
else
  warn "Milk-V Duo S (${DUO_IP}) did not respond to ping right now (normal if USB is unplugged or Windows Firewall blocks ICMP)."
fi

cat <<EOF

================================================================================
 SETUP COMPLETE — QUICK START
================================================================================
1. Start TPU Model Optimizer UI locally in WSL2:
   cd "${REPO_DIR}"
   npm run dev
   # Open http://localhost:3000 in your Windows browser

2. Compile exported TPU-MLIR Kit (.zip) -> .cvimodel:
   mkdir -p ~/yolo_deploy/calib_images && cd ~/yolo_deploy
   unzip ~/Downloads/yolov8n_sg2000_tpumlir_kit.zip
   # Place yolov8n.onnx in ~/yolo_deploy/ and sample .jpg/.png in calib_images/
   docker run --rm -it -v "\$PWD:/workspace" -w /workspace sophgo/tpuc_dev:latest \\
     bash -c "pip show tpu_mlir >/dev/null 2>&1 || pip install tpu_mlir; source /workspace/tpu-mlir/envsetup.sh 2>/dev/null || true; bash compile_tpumlir.sh"

3. Initialize Milk-V Duo S cross-compile toolchain (CV181x / SG2000):
   cd "${SDK_DIR}/duo-tdl-examples"
   source envsetup.sh
   # Select DuoS / SG2000 when prompted (downloads host-tools toolchain automatically)

4. Deploy compiled .cvimodel to Milk-V Duo S:
   scp yolov8n_cv181x_int8_bf16.cvimodel root@${DUO_IP}:/mnt/data/
================================================================================
EOF
