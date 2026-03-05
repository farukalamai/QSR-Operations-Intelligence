#!/usr/bin/env python3
"""
KitchenIQ — QSR Operations Intelligence
A multi-camera monitoring dashboard for quick-service restaurants.
Connects to NVIDIA VSS Backend API for Cosmos Reason 2 video understanding.

Usage:
    pip install gradio aiohttp --break-system-packages
    python3 kitcheniq.py --backend http://localhost:8100

Opens at http://localhost:3000
"""

import argparse
import asyncio
import json
import os
import time
import glob
from datetime import datetime
from typing import Optional

import aiohttp
import gradio as gr

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────

VSS_BACKEND = os.environ.get("VSS_BACKEND", "http://localhost:8100")
PREVIEW_ASSETS_DIR = os.environ.get("PREVIEW_ASSETS_DIR", "/tmp/vss-assets")

ZONES = [
    {"id": "kitchen-1", "label": "Kitchen - Prep and Grill", "rtsp": "", "stream_id": ""},
    {"id": "kitchen-2", "label": "Kitchen - Assembly and Fryer", "rtsp": "", "stream_id": ""},
    {"id": "pickup", "label": "Drive-Thru - Pickup Window", "rtsp": "", "stream_id": ""},
    {"id": "speaker", "label": "Drive-Thru - Speaker Zone", "rtsp": "", "stream_id": ""},
]

# QSR-specific prompts for Cosmos Reason 2
KITCHEN_CAPTION_PROMPT = (
    "You are monitoring a quick-service restaurant kitchen. "
    "Count the number of employees visible and describe what each person is doing. "
    "Note which stations are active (grill, fryer, prep, assembly). "
    "Identify if employees are actively working, idle, or absent. "
    "Report any food safety concerns. Start and end each sentence with a time stamp."
)

KITCHEN_SUMMARY_PROMPT = (
    "Combine these sequential captions into a concise kitchen operations summary. "
    "Track: employee count changes, station utilization, idle periods, and any anomalies. "
    "Format as start_time:end_time:observation."
)

KITCHEN_AGGREGATION_PROMPT = (
    "Create a QSR kitchen efficiency report from these observations. "
    "Include: total employee count, active stations, idle time percentage, "
    "drive-thru queue length, and any safety or bottleneck issues. "
    "Format in Markdown with clear sections."
)

# Alert definitions for cross-zone monitoring
ALERT_DEFINITIONS = [
    {"name": "ghost-kitchen", "events": ["no employees visible", "kitchen empty", "nobody in kitchen", "unmanned kitchen"]},
    {"name": "understaffed", "events": ["only one employee", "single worker", "understaffed", "short staffed"]},
    {"name": "long-wait", "events": ["cars waiting", "long queue", "vehicles backed up", "drive thru backup"]},
    {"name": "idle-station", "events": ["station not in use", "idle station", "empty station", "unattended station"]},
    {"name": "safety-concern", "events": ["no gloves", "no hairnet", "spill on floor", "food on floor", "unsafe"]},
]

session: Optional[aiohttp.ClientSession] = None


# ──────────────────────────────────────────────
# VSS API helpers
# ──────────────────────────────────────────────

async def get_session():
    global session
    if session is None or session.closed:
        session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30))
    return session


async def vss_health():
    try:
        s = await get_session()
        async with s.get(f"{VSS_BACKEND}/health/ready") as r:
            return r.status == 200
    except Exception:
        return False


async def vss_get_model():
    s = await get_session()
    async with s.get(f"{VSS_BACKEND}/models") as r:
        data = await r.json()
        return data["data"][0]["id"] if data.get("data") else None


async def vss_add_stream(rtsp_url: str, description: str, camera_id: str = ""):
    """Add RTSP stream to VSS, returns stream_id."""
    s = await get_session()
    payload = {
        "liveStreamUrl": rtsp_url.strip(),
        "description": description,
    }
    if camera_id:
        payload["camera_id"] = camera_id
    async with s.post(f"{VSS_BACKEND}/live-stream", json=payload) as r:
        data = await r.json()
        if r.status != 200:
            raise gr.Error(f"Failed to add stream: {data.get('message', str(data))}")
        return data["id"]


async def vss_start_summarization(stream_id: str, model: str, enable_chat: bool = True):
    """Start summarization + alerts on a stream."""
    s = await get_session()
    tools = [
        {"type": "alert", "alert": {"name": a["name"], "events": a["events"]}}
        for a in ALERT_DEFINITIONS
    ]
    payload = {
        "id": stream_id,
        "model": model,
        "chunk_duration": 15,
        "summary_duration": 120,
        "temperature": 0.3,
        "top_p": 0.3,
        "max_tokens": 512,
        "stream": True,
        "summarize": True,
        "enable_chat": enable_chat,
        "enable_chat_history": True,
        "prompt": KITCHEN_CAPTION_PROMPT,
        "caption_summarization_prompt": KITCHEN_SUMMARY_PROMPT,
        "summary_aggregation_prompt": KITCHEN_AGGREGATION_PROMPT,
        "tools": tools,
    }
    # Fire and forget — the summarization runs as SSE stream
    # We consume it in the background
    try:
        async with s.post(f"{VSS_BACKEND}/summarize", json=payload) as r:
            if r.status >= 400:
                err = await r.json()
                raise gr.Error(f"Summarization error: {err.get('message', str(err))}")
            # Read a few lines to confirm it started
            async for line in r.content:
                decoded = line.decode("utf-8").strip()
                if decoded.startswith("data: "):
                    return True
                break
    except asyncio.TimeoutError:
        pass
    return True


async def vss_remove_stream(stream_id: str):
    s = await get_session()
    async with s.delete(f"{VSS_BACKEND}/live-stream/{stream_id}") as r:
        return r.status == 200


async def vss_list_streams():
    s = await get_session()
    async with s.get(f"{VSS_BACKEND}/live-stream") as r:
        return await r.json()


async def vss_chat(stream_id: str, question: str):
    """Ask a question about a specific stream."""
    s = await get_session()
    model = await vss_get_model()
    payload = {
        "id": stream_id,
        "messages": [{"content": question, "role": "user"}],
        "model": model,
        "max_tokens": 512,
        "temperature": 0.3,
    }
    async with s.post(f"{VSS_BACKEND}/chat/completions", json=payload) as r:
        data = await r.json()
        if r.status >= 400:
            return f"Error: {data.get('message', str(data))}"
        return data.get("choices", [{}])[0].get("message", {}).get("content", "No response.")


async def vss_get_recent_alerts(stream_id: str = ""):
    s = await get_session()
    url = f"{VSS_BACKEND}/alerts/recent"
    if stream_id:
        url += f"?live_stream_id={stream_id}"
    try:
        async with s.get(url) as r:
            if r.status == 200:
                return await r.json()
    except Exception:
        pass
    return []


def get_preview_video(stream_id: str):
    """Get latest preview .ts chunk for a stream from mounted volume."""
    if not stream_id:
        return None
    asset_dir = os.path.join(PREVIEW_ASSETS_DIR, stream_id)
    if not os.path.isdir(asset_dir):
        return None
    # Touch the .ui_preview file so VSS keeps generating previews
    preview_marker = os.path.join(asset_dir, ".ui_preview")
    try:
        os.makedirs(os.path.dirname(preview_marker), exist_ok=True)
        with open(preview_marker, "a"):
            os.utime(preview_marker, None)
    except Exception:
        pass
    # Find the most recent .ts file
    ts_files = glob.glob(os.path.join(asset_dir, "*.ts"))
    if not ts_files:
        return None
    ts_files.sort(key=os.path.getmtime, reverse=True)
    # Return the newest file if it's recent (< 20 sec old)
    newest = ts_files[0]
    if time.time() - os.path.getmtime(newest) < 20:
        return newest
    return None


# ──────────────────────────────────────────────
# State tracking
# ──────────────────────────────────────────────

connected_streams = {}  # zone_id -> stream_id


# ──────────────────────────────────────────────
# UI Action handlers
# ──────────────────────────────────────────────

async def connect_cameras(rtsp1, rtsp2, rtsp3, rtsp4):
    """Connect 4 RTSP cameras to VSS."""
    urls = [rtsp1, rtsp2, rtsp3, rtsp4]
    results = []
    model = await vss_get_model()
    if not model:
        raise gr.Error("No VLM model available. Check VSS deployment.")

    for i, (url, zone) in enumerate(zip(urls, ZONES)):
        if not url or not url.strip():
            results.append(f"⬜ {zone['label']}: Skipped (no URL)")
            continue
        try:
            stream_id = await vss_add_stream(url, zone["label"], f"camera_{i+1}")
            connected_streams[zone["id"]] = stream_id
            results.append(f"🟢 {zone['label']}: Connected (ID: {stream_id[:8]}...)")
        except Exception as e:
            results.append(f"🔴 {zone['label']}: Failed — {str(e)}")

    return "\n".join(results)


async def start_monitoring():
    """Start summarization + alerts on all connected streams."""
    if not connected_streams:
        raise gr.Error("No cameras connected. Connect cameras first.")

    model = await vss_get_model()
    results = []
    for zone_id, stream_id in connected_streams.items():
        label = next((z["label"] for z in ZONES if z["id"] == zone_id), zone_id)
        try:
            await vss_start_summarization(stream_id, model, enable_chat=True)
            results.append(f"▶️ {label}: Monitoring started")
        except Exception as e:
            results.append(f"⚠️ {label}: {str(e)}")

    return "\n".join(results)


async def stop_all():
    """Remove all streams from VSS."""
    results = []
    for zone_id, stream_id in list(connected_streams.items()):
        label = next((z["label"] for z in ZONES if z["id"] == zone_id), zone_id)
        try:
            await vss_remove_stream(stream_id)
            results.append(f"⏹️ {label}: Stopped")
        except Exception as e:
            results.append(f"⚠️ {label}: {str(e)}")
    connected_streams.clear()
    return "\n".join(results) if results else "No active streams."


async def refresh_status():
    """Get current status of all streams and alerts."""
    streams = await vss_list_streams()
    healthy = await vss_health()

    status_lines = [
        f"**VSS Backend:** {'🟢 Online' if healthy else '🔴 Offline'}",
        f"**Active Streams:** {len(streams)}",
        "",
    ]
    for s in streams:
        status_lines.append(
            f"- **{s.get('description', 'Unknown')}** | ID: `{s['id'][:12]}` | URL: `{s.get('liveStreamUrl', 'N/A')}`"
        )

    # Get alerts
    alerts = await vss_get_recent_alerts()
    alert_text = ""
    if alerts:
        alert_lines = []
        for a in alerts[:20]:  # Last 20 alerts
            ts = a.get("ntpTimestamp", a.get("timestamp", ""))
            name = a.get("name", "unknown")
            details = a.get("details", "")
            events = ", ".join(a.get("detectedEvents", []))
            severity = "🔴" if name in ["ghost-kitchen"] else "🟡"
            alert_lines.append(f"{severity} **{name}** | {events}\n  {details}\n  _{ts}_")
        alert_text = "\n\n".join(alert_lines)
    else:
        alert_text = "✅ No alerts — all clear."

    return "\n".join(status_lines), alert_text


async def ask_question(question, zone_choice):
    """Ask a Q&A question about a specific zone or all zones."""
    if not question.strip():
        return "Please enter a question."
    if not connected_streams:
        return "No cameras connected. Connect cameras first."

    if zone_choice == "All Zones":
        # Ask across all connected streams, combine answers
        answers = []
        for zone_id, stream_id in connected_streams.items():
            label = next((z["label"] for z in ZONES if z["id"] == zone_id), zone_id)
            try:
                answer = await vss_chat(stream_id, question)
                answers.append(f"**{label}:**\n{answer}")
            except Exception as e:
                answers.append(f"**{label}:** Error — {str(e)}")
        return "\n\n---\n\n".join(answers)
    else:
        # Find the matching zone
        zone_id = None
        for z in ZONES:
            if z["label"] == zone_choice:
                zone_id = z["id"]
                break
        if not zone_id or zone_id not in connected_streams:
            return f"Zone '{zone_choice}' is not connected."
        stream_id = connected_streams[zone_id]
        return await vss_chat(stream_id, question)


def get_zone_previews():
    """Get preview videos for all 4 zones."""
    previews = []
    for zone in ZONES:
        stream_id = connected_streams.get(zone["id"], "")
        previews.append(get_preview_video(stream_id))
    return tuple(previews)


# ──────────────────────────────────────────────
# Custom CSS for dark QSR dashboard theme
# ──────────────────────────────────────────────

CUSTOM_CSS = """
/* Global dark theme overrides */
.gradio-container { max-width: 100% !important; }
.main { background: #0a0e1a !important; }
footer { display: none !important; }

/* Title styling */
.kitcheniq-title {
    background: linear-gradient(135deg, #0f1724 0%, #111d2e 100%);
    border: 1px solid #1e3a50;
    border-radius: 12px;
    padding: 16px 24px;
    margin-bottom: 8px;
}
.kitcheniq-title h1 {
    font-size: 1.5rem;
    background: linear-gradient(90deg, #22c55e, #4ade80);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
}
.kitcheniq-title p { color: #64748b; font-size: 0.75rem; margin: 0; }

/* Camera grid */
.camera-zone video { border-radius: 8px; }
.camera-zone .label-wrap { color: #94a3b8 !important; }

/* Status panel */
.status-panel { font-family: 'JetBrains Mono', monospace; font-size: 0.85rem; }

/* Alert styling */
.alert-feed { max-height: 400px; overflow-y: auto; }

/* Q&A chat */
.chat-panel textarea { background: #111827 !important; border-color: #1e3a50 !important; }
"""

HEADER_HTML = """
<div class="kitcheniq-title">
    <h1>🍳 KitchenIQ</h1>
    <p>QSR Operations Intelligence — Powered by NVIDIA Cosmos Reason 2 on Jetson AGX Thor</p>
</div>
"""


# ──────────────────────────────────────────────
# Build Gradio UI
# ──────────────────────────────────────────────
THEME = gr.themes.Base(
    primary_hue="green",
    neutral_hue="slate",
).set(
    body_background_fill="#0a0e1a",
    body_background_fill_dark="#0a0e1a",
    block_background_fill="#111827",
    block_background_fill_dark="#111827",
    block_border_color="#1e293b",
    block_border_color_dark="#1e293b",
    block_label_text_color="#94a3b8",
    block_title_text_color="#e2e8f0",
    input_background_fill="#0f172a",
    input_background_fill_dark="#0f172a",
    button_primary_background_fill="#16a34a",
    button_primary_background_fill_dark="#16a34a",
    button_primary_background_fill_hover="#22c55e",
)
def build_app():

    with gr.Blocks(
        title="KitchenIQ — QSR Operations Intelligence",
    ) as demo:

        gr.HTML(HEADER_HTML)

        # ── Camera Setup ──
        with gr.Accordion("📷 Camera Setup", open=True):
            with gr.Row():
                rtsp1 = gr.Textbox(label=ZONES[0]["label"], placeholder="rtsp://user:pass@ip:554/stream1", scale=1)
                rtsp2 = gr.Textbox(label=ZONES[1]["label"], placeholder="rtsp://user:pass@ip:554/stream2", scale=1)
            with gr.Row():
                rtsp3 = gr.Textbox(label=ZONES[2]["label"], placeholder="rtsp://user:pass@ip:554/stream3", scale=1)
                rtsp4 = gr.Textbox(label=ZONES[3]["label"], placeholder="rtsp://user:pass@ip:554/stream4", scale=1)
            with gr.Row():
                connect_btn = gr.Button("🔌 Connect Cameras", variant="primary", scale=1)
                start_btn = gr.Button("▶️ Start Monitoring", variant="primary", scale=1)
                stop_btn = gr.Button("⏹️ Stop All", variant="stop", scale=1)
            connection_status = gr.Textbox(label="Connection Status", interactive=False, lines=4)

        # ── Main Dashboard ──
        with gr.Row(equal_height=True):

            # Left: 2x2 Camera Previews
            with gr.Column(scale=2):
                gr.Markdown("### 📹 Live Camera Feeds")
                with gr.Row():
                    gr.HTML(
                        '<iframe src="http://192.168.0.11:1984/stream.html?src=kitchen1&mode=mse" '
                        'style="width:100%;height:280px;border:1px solid #1e293b;border-radius:8px;" '
                        'allow="autoplay" allowfullscreen></iframe>'
                    )
                    gr.HTML(
                        '<iframe src="http://192.168.0.11:1984/stream.html?src=kitchen2&mode=mse" '
                        'style="width:100%;height:280px;border:1px solid #1e293b;border-radius:8px;" '
                        'allow="autoplay" allowfullscreen></iframe>'
                    )
                with gr.Row():
                    gr.HTML(
                        '<iframe src="http://192.168.0.11:1984/stream.html?src=pickup&mode=mse" '
                        'style="width:100%;height:280px;border:1px solid #1e293b;border-radius:8px;" '
                        'allow="autoplay" allowfullscreen></iframe>'
                    )
                    gr.HTML(
                        '<iframe src="http://192.168.0.11:1984/stream.html?src=speaker&mode=mse" '
                        'style="width:100%;height:280px;border:1px solid #1e293b;border-radius:8px;" '
                        'allow="autoplay" allowfullscreen></iframe>'
                    )

            # Right: Status + Alerts + Q&A
            with gr.Column(scale=1):

                with gr.Tabs():
                    # Status Tab
                    with gr.Tab("📊 Status"):
                        refresh_btn = gr.Button("🔄 Refresh", variant="secondary", size="sm")
                        status_display = gr.Markdown(
                            value="Click **Refresh** to check system status.",
                            elem_classes="status-panel",
                        )

                    # Alerts Tab
                    with gr.Tab("🚨 Alerts"):
                        alerts_display = gr.Markdown(
                            value="Alerts will appear here after monitoring starts.",
                            elem_classes="alert-feed",
                        )

                    # Q&A Tab
                    with gr.Tab("💬 Ask AI"):
                        zone_selector = gr.Dropdown(
                            label="Ask about",
                            choices=["All Zones"] + [z["label"] for z in ZONES],
                            value="All Zones",
                        )
                        question_box = gr.Textbox(
                            label="Question",
                            placeholder="How many employees are in the kitchen right now?",
                            lines=2,
                            elem_classes="chat-panel",
                        )
                        ask_btn = gr.Button("🔍 Ask", variant="primary")
                        answer_display = gr.Markdown(value="")

                        gr.Markdown("**Suggested Questions:**")
                        with gr.Row():
                            q1 = gr.Button("How many employees?", size="sm", variant="secondary")
                            q2 = gr.Button("Any safety concerns?", size="sm", variant="secondary")
                        with gr.Row():
                            q3 = gr.Button("Drive-thru queue?", size="sm", variant="secondary")
                            q4 = gr.Button("Which stations idle?", size="sm", variant="secondary")

        # ── Event Handlers ──

        connect_btn.click(
            fn=connect_cameras,
            inputs=[rtsp1, rtsp2, rtsp3, rtsp4],
            outputs=[connection_status],
        )

        start_btn.click(
            fn=start_monitoring,
            inputs=[],
            outputs=[connection_status],
        )

        stop_btn.click(
            fn=stop_all,
            inputs=[],
            outputs=[connection_status],
        )

        refresh_btn.click(
            fn=refresh_status,
            inputs=[],
            outputs=[status_display, alerts_display],
        )

        ask_btn.click(
            fn=ask_question,
            inputs=[question_box, zone_selector],
            outputs=[answer_display],
        )

        # Suggested question shortcuts
        for btn, q in [
            (q1, "How many employees are currently visible in the kitchen?"),
            (q2, "Are there any food safety concerns visible?"),
            (q3, "How many cars are in the drive-thru queue?"),
            (q4, "Which kitchen stations appear idle or unattended?"),
        ]:
            btn.click(
                fn=lambda question=q: (question,),
                outputs=[question_box],
            ).then(
                fn=ask_question,
                inputs=[question_box, zone_selector],
                outputs=[answer_display],
            )

        # Preview refresh
 

    return demo


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="KitchenIQ — QSR Operations Intelligence")
    parser.add_argument("--backend", default=VSS_BACKEND, help="VSS backend URL")
    parser.add_argument("--port", type=int, default=3000, help="Port to run on")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--assets-dir", default=PREVIEW_ASSETS_DIR, help="Path to VSS preview assets")
    args = parser.parse_args()

    VSS_BACKEND = args.backend
    PREVIEW_ASSETS_DIR = args.assets_dir

    print(f"""
    ╔══════════════════════════════════════════════╗
    ║          🍳 KitchenIQ Dashboard              ║
    ║   QSR Operations Intelligence System         ║
    ║                                              ║
    ║   VSS Backend:  {VSS_BACKEND:<27s}║
    ║   Dashboard:    http://{args.host}:{str(args.port):<14s}  ║
    ║   Assets Dir:   {PREVIEW_ASSETS_DIR:<27s}║
    ║                                              ║
    ║   Powered by NVIDIA Cosmos Reason 2          ║
    ╚══════════════════════════════════════════════╝
    """)

    demo = build_app()
    demo.queue()
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=False,
        theme=THEME,
        css=CUSTOM_CSS
    )