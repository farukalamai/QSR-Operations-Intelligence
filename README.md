# KitchenIQ — AI-Powered QSR Operations Intelligence

> **NVIDIA Cosmos Cookoff 2026 Submission**
> Multi-camera video analytics for quick-service restaurants using Cosmos Reason 2 on Jetson AGX Thor.

https://farukalamai.substack.com/p/kitcheniq-qsr-operations-intelligence

---

## Problem Statement

Quick-service restaurants (QSRs) face a $300B+ operational challenge: **labor inefficiency during peak hours**. Drive-thru times spike, orders back up, and managers can't see everything at once. The gap between incoming customer demand and kitchen capacity creates bottlenecks that cost time and revenue.

Existing solutions are single-camera analytics tools that detect objects but don't **understand operations**. They can't correlate what's happening across kitchen, pickup window, and drive-thru to make intelligent staffing decisions.

## Solution

**KitchenIQ** connects **4 camera zones** through the NVIDIA VSS Blueprint, processes each feed with **Cosmos Reason 2** running locally on **Jetson AGX Thor**, and provides:

- **Cross-zone operational intelligence** — correlates signals across kitchen, pickup, and drive-thru cameras
- **Natural language Q&A** — managers ask "How many employees are in the kitchen?" and get instant answers from live video
- **Real-time alerts** — ghost kitchen, understaffing, demand-supply mismatch, pickup bottleneck, safety concerns
- **Edge-deployed** — all video processing stays on-device, no cloud uploads, privacy-preserving

### How Cosmos Reason 2 Fits

Cosmos Reason 2 is the VLM at the core of our pipeline. For each 15-second chunk from each camera, it generates rich captions like:

> *"There are two people present. Person 1 is standing near the grill station, wearing black clothing and appears to be preparing food. Person 2 is located further back in the kitchen, engaged in preparation at a different workstation. Both individuals appear to be actively working. The grill station is clearly active. No obvious food safety issues can be identified."*

These captions are stored in vector and graph databases (via VSS CA-RAG), enabling both real-time alerting and historical Q&A across all camera zones.

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                     JETSON AGX THOR                           │
│                                                               │
│  ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐           │
│  │Kitchen 1│ │Kitchen 2│ │ Pickup  │ │ Speaker │  (4x RTSP) │
│  └────┬────┘ └────┬────┘ └────┬────┘ └────┬────┘           │
│       └────────────┼──────────┼────────────┘                 │
│                    ▼                                          │
│       ┌────────────────────────┐                             │
│       │   NVIDIA VSS Blueprint │ Port 8100 (API)             │
│       │  ┌──────────────────┐  │                             │
│       │  │ Cosmos Reason 2  │  │ LOCAL VLM (8B, ~40GB)       │
│       │  │ (8B on Thor GPU) │  │                             │
│       │  └──────────────────┘  │                             │
│       │  ┌──────────────────┐  │                             │
│       │  │ CA-RAG Pipeline  │  │ Vector DB + Graph DB        │
│       │  └──────────────────┘  │                             │
│       └───────────┬────────────┘                             │
│                   │ REST API                                  │
│       ┌───────────▼────────────┐                             │
│       │   KitchenIQ Dashboard  │ Port 3000 (Gradio)          │
│       │  • 4-camera live feeds │                             │
│       │  • Cross-zone alerts   │                             │
│       │  • Natural language Q&A│                             │
│       └────────────────────────┘                             │
│                                                               │
│  Remote (build.nvidia.com):                                  │
│  • Llama 3.1 70B (LLM) • Embedding NIM • Reranker NIM       │
└──────────────────────────────────────────────────────────────┘
```

## Alert Types (Cross-Zone Intelligence)

| Alert | Zones | What it Detects |
|-------|-------|-----------------|
| Ghost Kitchen | Kitchen 1+2 | No employees for 2+ minutes |
| Understaffed | Kitchen 1+2 | Below minimum staff threshold |
| Demand-Supply Mismatch | All 4 | High drive-thru queue + low kitchen staff |
| Pickup Bottleneck | Pickup + Kitchen | Cars waiting + kitchen idle |
| Safety Concern | Kitchen 1+2 | No gloves, spills, unsafe behavior |

## Hardware

- **NVIDIA Jetson AGX Thor** — 128GB unified memory, Blackwell GPU
- **JetPack 7.0**, CUDA 13.0, Driver 580.00
- **4x RTSP IP cameras** (2 kitchen + 1 pickup window + 1 drive-thru speaker)

## Quick Start

### Prerequisites

- NVIDIA Jetson AGX Thor with JetPack 7.0
- Docker installed
- NVIDIA API Key (for remote LLM/embedding NIMs)
- NGC API Key
- HuggingFace Token

### Step 1: Deploy VSS

```bash
git clone https://github.com/NVIDIA-AI-Blueprints/video-search-and-summarization.git
cd video-search-and-summarization/deploy/docker/remote_llm_deployment

# Edit .env with your API keys
nano .env
# Set: NGC_API_KEY, NVIDIA_API_KEY, HF_TOKEN

# Start the system cache cleaner
sudo sh ../../scripts/sys_cache_cleaner.sh &

# Login to NGC
docker login nvcr.io  # Username: $oauthtoken, Password: NGC_API_KEY

# Deploy
docker compose up -d
```

Wait for Cosmos Reason 2 to initialize (~10-30 min on first run).

### Step 2: Install go2rtc (for live camera feeds in browser)

```bash
cd ~/kitcheniq
wget https://github.com/AlexxIT/go2rtc/releases/latest/download/go2rtc_linux_arm64
chmod +x go2rtc_linux_arm64

# Edit go2rtc.yaml with your camera RTSP URLs
nano go2rtc.yaml

# Start
./go2rtc_linux_arm64 &
```

### Step 3: Run KitchenIQ

```bash
cd ~/kitcheniq
python3 -m venv venv
source venv/bin/activate
pip install gradio aiohttp

python3 kitcheniq.py
```

Open `http://<THOR_IP>:3000` in your browser.

### Step 4: Connect Cameras

1. Enter 4 RTSP URLs in the Camera Setup section
2. Click **Connect Cameras**
3. Click **Start Monitoring**
4. Wait 2-3 minutes for captions to accumulate
5. Use **Ask AI** tab to query any camera zone


## Tech Stack

| Component | Technology |
|-----------|-----------|
| VLM | NVIDIA Cosmos Reason 2 (8B) — local on Thor |
| Video Pipeline | NVIDIA VSS Blueprint 2.4.1 |
| Edge Hardware | NVIDIA Jetson AGX Thor (128GB) |
| Dashboard | Gradio (Python) |
| Camera Proxy | go2rtc (RTSP to MSE/WebRTC) |
| LLM | Llama 3.1 70B (remote, build.nvidia.com) |
| Vector DB | Milvus (via VSS) |
| Graph DB | Neo4j (via VSS) |


## Impact

- **QSR drive-thru market**: $300B+ in the US alone
- **Even 5% efficiency improvement** = massive ROI for restaurant chains
- **Edge-deployed**: Privacy-preserving, no cloud video uploads
- **Real-world tested**: Running on actual restaurant camera feeds, not synthetic data

## Competition Alignment

| Criteria | How KitchenIQ Addresses It |
|----------|---------------------------|
| **Cosmos Reason 2** | Core VLM powering all video understanding across 4 cameras |
| **Physical AI** | Real-world kitchen monitoring with physical scene understanding |
| **Quality of Ideas** | Cross-zone reasoning — not just single-camera analytics |
| **Technical Implementation** | VSS + custom alert engine + multi-stream processing |
| **Design** | Restaurant-manager-friendly Gradio dashboard |
| **Impact** | Addresses real QSR operational pain point at scale |

