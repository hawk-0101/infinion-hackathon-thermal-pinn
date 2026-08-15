from typing import TypedDict, Annotated, List
from langgraph.graph import StateGraph, END
import operator
import json
import torch
from thermal_pinn import load_or_train_pinn

# Try to import local Ollama
try:
    import ollama
    OLLAMA_AVAILABLE = True
except:
    OLLAMA_AVAILABLE = False
    print("Warning: Ollama not available")

class AgentState(TypedDict):
    code: str
    language: str
    extracted_params: dict
    thermal_analysis: dict
    physics_violations: List[dict]
    llm_suggestions: str
    final_report: str

# Load PINN once globally
PINN_MODEL = load_or_train_pinn()

def extract_code_params(state: AgentState):
    """Parse C/Python code for hardware parameters"""
    code = state["code"]
    params = {
        "duty_cycle": 0.5,  # Default
        "frequency": 100.0,  # kHz
        "current": 1.0,     # A
        "has_pwm": "pwm" in code.lower() or "PWM" in code,
        "has_delay": "delay" in code.lower(),
        "has_interrupt": "interrupt" in code.lower() or "ISR" in code.upper()
    }
    
    # Simple regex-free extraction
    lines = code.split('\n')
    for line in lines:
        line = line.lower()
        if 'duty' in line and '=' in line:
            try:
                val = float(line.split('=')[1].split(';')[0].strip())
                if 0 <= val <= 1:
                    params["duty_cycle"] = val
            except:
                pass
        if 'freq' in line and '=' in line:
            try:
                val = float(line.split('=')[1].split(';')[0].strip())
                params["frequency"] = val
            except:
                pass
    
    return {"extracted_params": params}

def physics_validator(state: AgentState):
    """Run PINN thermal simulation"""
    params = state["extracted_params"]
    
    # Prepare input: [duty, freq_khz, current, time=5s (steady state approaching)]
    inputs = torch.tensor([[
        params["duty_cycle"],
        params["frequency"],
        params["current"],
        5.0  # Check at 5 seconds
    ]], dtype=torch.float32)
    
    with torch.no_grad():
        temp = PINN_MODEL(inputs).item()
    
    # Physics-based constraint checking
    violations = []
    
    if temp > 150:
        violations.append({
            "type": "thermal_runaway",
            "severity": "CRITICAL",
            "predicted_temp": round(temp, 1),
            "limit": 150,
            "fix": f"Reduce duty cycle from {params['duty_cycle']} to <{0.9 * 150/temp:.2f}"
        })
    
    if params["duty_cycle"] > 0.9 and params["current"] > 3:
        violations.append({
            "type": "high_stress_operation",
            "severity": "WARNING",
            "message": "High current + high duty cycle accelerates electromigration"
        })
    
    return {
        "thermal_analysis": {
            "predicted_temp": round(temp, 1),
            "safe": temp < 150
        },
        "physics_violations": violations
    }

def local_llm_analysis(state: AgentState):
    """Use Ollama local model for code review"""
    if not OLLAMA_AVAILABLE:
        return {"llm_suggestions": "Local LLM not available - using physics only"}
    
    code = state["code"]
    thermal = state["thermal_analysis"]
    
    prompt = f"""You are an expert Infineon validation engineer reviewing embedded C code.
    
Code:
{code}

Thermal Analysis: Junction temp = {thermal['predicted_temp']}°C (Safe: {thermal['safe']})

Identify:
1. Logic errors
2. MISRA C violations
3. Efficiency issues

Respond in STRICT JSON:
{{"issues": [{{"line": "approx", "issue": "description", "fix": "solution"}}], "summary": "text"}}"""

    try:
        response = ollama.generate(
            model='qwen2.5-coder:7b',
            prompt=prompt,
            options={'temperature': 0, 'num_predict': 500}
        )
        return {"llm_suggestions": response['response']}
    except Exception as e:
        return {"llm_suggestions": f"LLM Error: {str(e)}"}

def report_generator(state: AgentState):
    """Compile final report"""
    violations = state["physics_violations"]
    thermal = state["thermal_analysis"]
    llm = state["llm_suggestions"]
    
    report = "**🔬 INFINEON PHYSICS-AWARE BUG REPORT**\n\n"
    
    if violations:
        report += "**⚠️ PHYSICS VIOLATIONS DETECTED:**\n"
        for v in violations:
            report += f"- **{v['type'].upper()}** [Severity: {v['severity']}]\n"
            if 'predicted_temp' in v:
                report += f"  Predicted: {v['predicted_temp']}°C (Limit: 150°C)\n"
            if 'fix' in v:
                report += f"  **Fix:** {v['fix']}\n"
            report += "\n"
    else:
        report += "✅ **No physics violations detected**\n"
    
    report += f"\n**Thermal Profile:** {thermal['predicted_temp']}°C junction temperature\n"
    report += f"\n**AI Analysis:**\n{llm}\n"
    
    return {"final_report": report}

# Build Graph
workflow = StateGraph(AgentState)
workflow.add_node("extract", extract_code_params)
workflow.add_node("physics", physics_validator)
workflow.add_node("llm", local_llm_analysis)
workflow.add_node("report", report_generator)

workflow.set_entry_point("extract")
workflow.add_edge("extract", "physics")
workflow.add_edge("physics", "llm")
workflow.add_edge("llm", "report")
workflow.add_edge("report", END)

agent = workflow.compile()

def analyze_code(code: str, language: str = "c"):
    """Main entry point"""
    result = agent.invoke({
        "code": code,
        "language": language,
        "extracted_params": {},
        "thermal_analysis": {},
        "physics_violations": [],
        "llm_suggestions": "",
        "final_report": ""
    })
    return result["final_report"]