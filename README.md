![CI Pipeline](https://github.com/Gauravv620/Cricket-Win-Probability-Model/actions/workflows/ci.yml/badge.svg)

# 🏏 CricPulse AI — Cricket Win Probability & Strategy Cockpit

A modern, high-performance **Cricket Win Probability Engine** combining machine learning (Calibrated Random Forest) with an interactive **Local LLM Cricket Strategy Analyst** (Ollama Llama-3.2:3b).

Designed with a **single-screen executive cockpit dashboard layout**, glassmorphic cyber-stadium aesthetics, and real-time asynchronous telemetry.

---

## 🌟 Key Features

### 1. 🖥️ True Single-Screen Executive Dashboard
- **No Endless Scrolling**: All critical components—Match Inputs, Win Probability Gauge, What-If Trajectory Chart, Telemetry Stats, and Strategy Chatbot—fit gracefully in **one view** on standard desktop screens (1080p, 1440p, and laptops).
- **Fluid Responsiveness**: Gracefully adapts to tablets and mobile viewports with smooth card flow.

### 2. ⚡ Real-Time Asynchronous (AJAX) Engine
- **Zero Full-Page Reloads**: Adjusting sliders, entering numbers, or clicking scenario presets recalculates probabilities in **< 15ms** without screen flicker or losing chat context.
- **Smooth Animations**: Animated percentage number counters, dynamic SVG circular radial sweep, and animated head-to-head battle bars.

### 3. 🎯 Smart Match Equation Auto-Sync
- Eliminates mathematical mismatch errors (`Score + Runs Required == Target`).
- Adjusting Current Score or Target automatically updates Runs Required.
- Editing Runs Required automatically updates Target.
- Interactive wicket pills (`0` through `9`) with 1-click selection and glowing visual states.
- Dual Balls & Overs slider with live feedback (`48 balls = 8.0 ov`).

### 4. 📈 Interactive What-If Sensitivity Chart
- High-resolution SVG area chart with radiant gradient fill under the probability curve.
- Dynamic marker highlighting the current match state with a pulsating indicator.
- Interactive hover tooltips displaying exact probability and balls remaining for any point.

### 5. 🤖 Tactical AI Match Analyst & Chatbot
- **Tactical Overview**: Parallel background AI commentary powered by local Ollama (`llama3.2:3b`).
- **Strategy Chatbot**: Chatbot with 1-click tactical prompt chips (*"Next 3 overs strategy"*, *"Boundary frequency"*, *"Impact if 1 wicket falls"*), bouncing-dots typing indicator, and verified cricket arithmetic safeguards.

---

## 🚀 Quick Start

### 1. Activate Environment & Run Application
```powershell
# Navigate to the project directory
cd "c:\Users\Aashu\OneDrive\Desktop\cricket_win_probability_ai"

# Run with virtual environment Python
.\.venv\Scripts\python.exe app.py
```

### 2. Open in Browser
Open your browser and navigate to:
```
http://127.0.0.1:5000
```

### 3. (Optional) Run Local Ollama for AI Analysis
For live AI match commentary and chatbot responses, ensure Ollama is running:
```powershell
ollama run llama3.2:3b
```
*(Note: If Ollama is not running, the Machine Learning Win Probability calculations and What-If charts will continue to function at full speed with built-in analytical commentary fallback).*

---

## 🛠️ Architecture & API Endpoints

| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `/` | `GET` / `POST` | Serves the full single-screen dashboard with pre-calculated initial telemetry. |
| `/api/predict` | `POST` | High-speed JSON endpoint returning win probability, run rates, pressure delta, and SVG graph coordinates in < 15ms. |
| `/api/explain` | `POST` | Asynchronous endpoint generating tactical commentary via local Ollama without blocking UI interactions. |
| `/chat` | `POST` | Interactive cricket expert chat endpoint with strict verification and unit safeguards. |

---

## 🎨 Design System
- **Theme**: Deep Cyber-Cricket Stadium Midnight (`#060911` / `#0b1120`).
- **Glassmorphism**: Translucent cards with `backdrop-filter: blur(14px)` and subtle border glows.
- **Color Coding**:
  - 🟢 **Emerald (`#10b981`)**: Favored to Win (≥ 65%)
  - 🟡 **Amber (`#f59e0b`)**: Balanced Chase (40% - 64%)
  - 🔴 **Rose (`#f43f5e`)**: High Pressure (< 40%)
  - 🔵 **Cyan (`#38bdf8`)**: Pace, Match Telemetry & Statistics
