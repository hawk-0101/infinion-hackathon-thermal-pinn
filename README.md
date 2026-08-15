# Infineon Hackathon: Thermal PINN + Agentic Bug Hunter

Hackathon submission combining a **Physics-Informed Neural Network (PINN) for chip junction-temperature modeling** with a **LangGraph agent** that statically inspects embedded C/Python firmware for thermal and hardware violations. The PINN models Infineon AURIX/OPTIREG-class device thermal behavior (heat equation soft constraints), and the agent extracts PWM/duty-cycle/frequency/current parameters from firmware, runs them through the PINN, flags physics violations, and produces an LLM-assisted fix report via local **Ollama**.

## Overview

**Thermal PINN** (`thermal_pinn.py`)
- Input `[duty_cycle, frequency_kHz, current_A, time_s]` → predicted junction temperature
- Physics constants: thermal diffusivity α=0.9 mm²/s, R_ds(on)=0.05 Ω, R_th=45 °C/W, ambient 25 °C
- Physics loss enforces the heat equation (autograd-based derivative constraints on the network output)
- Trained on-the-fly (`load_or_train_pinn`) and cached as `models/thermal_pinn.pt`

**Agentic Bug Hunter** (`agent_core.py`)
- LangGraph `StateGraph` pipeline: `extract_code_params → physics_validator → llm_suggestions → final_report`
- Rule-based parameter extraction (duty cycle, frequency, current, PWM/delay/interrupt detection)
- Physics validator flags thermal excursions from PINN predictions
- Optional Ollama integration for natural-language remediation suggestions
- Works for both C (`.cpp`) and Python firmware inputs

## Tech Stack

- Python, PyTorch (PINN)
- LangGraph (agent state machine), Ollama (local LLM)
- NumPy, Jupyter notebooks

## How to Run

```bash
pip install torch langgraph ollama

# Train/serve the thermal PINN and run the full agent on sample firmware
python agent_core.py        # runs the state graph on sample_bug.cpp-style input

# Or explore interactively
jupyter notebook agent_core.ipynb   # agent pipeline
jupyter notebook thermal_pinn.ipynb # PINN training + physics loss
```

The agent prints: extracted params → PINN thermal analysis → physics violations → LLM suggestions → final report.

## Author

**Harish K** | M.Tech AI, Amrita Vishwa Vidyapeetham
- Email: 11harishjackie@gmail.com
- LinkedIn: https://linkedin.com/in/harish-k-717161186