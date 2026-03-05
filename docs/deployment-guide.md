# KitchenIQ Deployment Guide

## Prerequisites

- NVIDIA Jetson AGX Thor with JetPack 7.0
- Docker and Docker Compose installed
- 4x RTSP IP cameras
- API Keys: NGC, NVIDIA API (build.nvidia.com), HuggingFace

## Step 1: Deploy NVIDIA VSS Blueprint

The VSS Blueprint provides the video ingestion pipeline with Cosmos Reason 2 VLM.

```bash
# Clone VSS repository
git clone https://github.com/NVIDIA-AI-Blueprints/video-search-and-summarization.git
cd video-search-and-summarization/deploy/docker/remote_llm_deployment

# Configure API keys
cp ~/kitcheniq/config/vss-env-example .env
nano .env  # Add your actual API keys

# Start system cache cleaner (required for Jetson)
sudo sh ../../scripts/sys_cache_cleaner.sh &

# Login to NVIDIA Container Registry
docker login nvcr.io
# Username: $oauthtoken
# Password: <your NGC_API_KEY>

# Deploy all services
docker compose up -d
```

First launch takes 10-30 minutes as Cosmos Reason 2 (8B) downloads from HuggingFace and builds a TensorRT engine optimized for Thor's Blackwell GPU.

Verify deployment:
```bash
# Check health
curl -s http://localhost:8100/health/ready

# Check model loaded
curl -s http://localhost:8100/models | python3 -m json.tool
# Should show: Cosmos-Reason2-8B
```

## Step 2: Install go2rtc for Browser Streaming

go2rtc converts RTSP camera feeds to browser-playable MSE/WebRTC streams.

```bash
cd ~/kitcheniq

# Download ARM64 binary
wget https://github.com/AlexxIT/go2rtc/releases/latest/download/go2rtc_linux_arm64
chmod +x go2rtc_linux_arm64

# Configure your cameras
nano go2rtc.yaml
# Replace RTSP URLs with your actual camera URLs

# Start go2rtc
./go2rtc_linux_arm64 &
```

Verify at http://<THOR_IP>:1984 — you should see all 4 streams.

## Step 3: Run KitchenIQ Dashboard

```bash
cd ~/kitcheniq

# Create virtual environment
python3 -m venv venv
source venv/bin/activate
pip install gradio aiohttp

# Run
python3 kitcheniq.py
```

Dashboard available at http://<THOR_IP>:3000

## Step 4: Connect and Monitor

1. Enter 4 RTSP URLs in the Camera Setup section
2. Click **Connect Cameras** — registers streams with VSS
3. Click **Start Monitoring** — starts Cosmos Reason 2 analysis + alerts
4. Wait 2-3 minutes for the RAG pipeline to index captions
5. Use **Ask AI** to query cameras
6. Check **Alerts** tab for detected issues

## Deployment Topology

| Component | Location | Port |
|-----------|----------|------|
| VSS Backend API | Docker on Thor | 8100 |
| VSS Native UI | Docker on Thor | 9100 |
| Cosmos Reason 2 | Docker on Thor (GPU) | internal |
| Llama 3.1 70B | Remote (build.nvidia.com) | external |
| Embedding NIM | Remote (build.nvidia.com) | external |
| Reranker NIM | Remote (build.nvidia.com) | external |
| Milvus (Vector DB) | Docker on Thor | 19530 |
| Neo4j (Graph DB) | Docker on Thor | 7474 |
| go2rtc | Native on Thor | 1984 |
| KitchenIQ Dashboard | Native on Thor | 3000 |

## Troubleshooting

**VSS not accessible**: Check `docker ps` and `docker logs <container_id>`

**Guardrails failed**: Set `DISABLE_GUARDRAILS=true` in .env and restart

**Q&A returns "no information"**: Wait 3-5 minutes for enough captions to accumulate in the vector DB

**Camera not connecting**: Verify RTSP URL works with `ffprobe rtsp://...`

**Docker permission denied**: Run `newgrp docker` or use `sudo docker compose`
