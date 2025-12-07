from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel
from agent import AutonomousAgent
from pathlib import Path
import asyncio
import json
from typing import Optional
from datetime import datetime

app = FastAPI(title="Autonomous Task Assistant")

agent = AutonomousAgent()


class TaskRequest(BaseModel):
    task: str
    success_criteria: Optional[str] = None


@app.on_event("startup")
async def startup():
    """Initialize agent on startup"""
    agent.initialize()


@app.get("/", response_class=HTMLResponse)
async def get_dashboard():
    """Serve the web dashboard"""
    html_content = get_dashboard_html()
    return HTMLResponse(content=html_content)


@app.post("/api/task")
async def execute_task(request: TaskRequest):
    """Execute a task synchronously"""
    try:
        result = await agent.run_task(request.task, request.success_criteria)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/task/stream")
async def stream_task(task: str, success_criteria: str = None):
    """Stream task execution progress"""
    async def generate():
        try:
            yield f"data: {json.dumps({'status': 'starting', 'message': 'Initializing task execution...'})}\n\n"
            await asyncio.sleep(0.5)
            
            yield f"data: {json.dumps({'status': 'processing', 'message': f'Task: {task}'})}\n\n"
            await asyncio.sleep(0.5)
            
            result = await agent.run_task(task, success_criteria)
            
            yield f"data: {json.dumps({'status': 'complete', 'result': result})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'status': 'error', 'message': str(e)})}\n\n"
    
    return StreamingResponse(generate(), media_type="text/event-stream")


@app.get("/api/outputs")
async def list_outputs():
    """List all output files"""
    try:
        output_dir = Path("outputs")
        if not output_dir.exists():
            return {"files": []}
        
        files = []
        for file in output_dir.iterdir():
            if file.is_file():
                files.append({
                    "name": file.name,
                    "size": file.stat().st_size,
                    "modified": datetime.fromtimestamp(file.stat().st_mtime).isoformat()
                })
        
        return {"files": files}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def get_dashboard_html() -> str:
    """Get the dashboard HTML with modern design"""
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Autonomous Task Assistant</title>
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
        <style>
            * { margin: 0; padding: 0; box-sizing: border-box; }
            
            body {
                font-family: 'Inter', sans-serif;
                background: #0a0e27;
                min-height: 100vh;
                color: #e2e8f0;
                position: relative;
                overflow-x: hidden;
            }
            
            body::before {
                content: '';
                position: fixed;
                top: 0;
                left: 0;
                right: 0;
                bottom: 0;
                background:
                    radial-gradient(circle at 20% 30%, rgba(96, 165, 250, 0.15) 0%, transparent 50%),
                    radial-gradient(circle at 80% 70%, rgba(168, 85, 247, 0.15) 0%, transparent 50%);
                pointer-events: none;
                z-index: 0;
            }
            
            .container {
                max-width: 1400px;
                margin: 0 auto;
                padding: 40px 20px;
                position: relative;
                z-index: 1;
            }
            
            .header {
                background: linear-gradient(135deg, rgba(30, 41, 59, 0.95) 0%, rgba(15, 23, 42, 0.95) 100%);
                backdrop-filter: blur(20px);
                padding: 40px;
                border-radius: 24px;
                margin-bottom: 40px;
                border: 1px solid rgba(255, 255, 255, 0.1);
                box-shadow:
                    0 20px 60px rgba(0, 0, 0, 0.4),
                    inset 0 1px 0 rgba(255, 255, 255, 0.1);
                animation: fadeIn 0.6s ease-out;
            }
            
            @keyframes fadeIn {
                from { opacity: 0; transform: translateY(-20px); }
                to { opacity: 1; transform: translateY(0); }
            }
            
            h1 {
                background: linear-gradient(135deg, #60a5fa 0%, #a78bfa 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                background-clip: text;
                font-size: 3rem;
                font-weight: 700;
                margin-bottom: 12px;
                letter-spacing: -0.02em;
            }
            
            .subtitle {
                color: #94a3b8;
                font-size: 1.1rem;
            }
            
            .card {
                background: linear-gradient(135deg, rgba(30, 41, 59, 0.95) 0%, rgba(15, 23, 42, 0.95) 100%);
                backdrop-filter: blur(20px);
                padding: 32px;
                border-radius: 20px;
                border: 1px solid rgba(255, 255, 255, 0.1);
                box-shadow:
                    0 20px 60px rgba(0, 0, 0, 0.4),
                    inset 0 1px 0 rgba(255, 255, 255, 0.1);
                margin-bottom: 30px;
                transition: transform 0.3s ease;
            }
            
            .card:hover {
                transform: translateY(-4px);
            }
            
            h2 {
                color: #f1f5f9;
                font-size: 1.5rem;
                margin-bottom: 24px;
                font-weight: 600;
            }
            
            label {
                display: block;
                margin-bottom: 10px;
                color: #cbd5e1;
                font-weight: 500;
                font-size: 0.95rem;
            }
            
            textarea {
                width: 100%;
                padding: 16px;
                background: rgba(15, 23, 42, 0.9);
                border: 2px solid rgba(148, 163, 184, 0.2);
                border-radius: 12px;
                font-size: 1rem;
                color: #e2e8f0;
                font-family: 'Inter', sans-serif;
                resize: vertical;
                min-height: 120px;
                transition: all 0.3s ease;
            }
            
            textarea:focus {
                outline: none;
                border-color: #60a5fa;
                box-shadow: 0 0 0 4px rgba(96, 165, 250, 0.1);
                background: rgba(15, 23, 42, 1);
            }
            
            textarea::placeholder {
                color: #64748b;
            }
            
            button {
                background: linear-gradient(135deg, #3b82f6 0%, #8b5cf6 100%);
                color: white;
                padding: 16px 32px;
                border: none;
                border-radius: 12px;
                font-size: 1.05rem;
                font-weight: 600;
                cursor: pointer;
                transition: all 0.3s ease;
                box-shadow: 0 8px 20px rgba(59, 130, 246, 0.3);
                position: relative;
                overflow: hidden;
            }
            
            button::before {
                content: '';
                position: absolute;
                top: 0;
                left: -100%;
                width: 100%;
                height: 100%;
                background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.2), transparent);
                transition: left 0.5s;
            }
            
            button:hover::before {
                left: 100%;
            }
            
            button:hover {
                transform: translateY(-2px);
                box-shadow: 0 12px 30px rgba(59, 130, 246, 0.4);
            }
            
            button:disabled {
                background: linear-gradient(135deg, #475569 0%, #334155 100%);
                cursor: not-allowed;
                transform: none;
                box-shadow: none;
            }
            
            .result-box {
                background: rgba(15, 23, 42, 0.7);
                border: 1px solid rgba(148, 163, 184, 0.2);
                border-radius: 12px;
                padding: 24px;
                min-height: 300px;
                max-height: 600px;
                overflow-y: auto;
                font-family: 'SF Mono', Monaco, 'Courier New', monospace;
                font-size: 0.9rem;
                line-height: 1.7;
            }
            
            .result-box::-webkit-scrollbar {
                width: 8px;
            }
            
            .result-box::-webkit-scrollbar-track {
                background: rgba(15, 23, 42, 0.5);
                border-radius: 4px;
            }
            
            .result-box::-webkit-scrollbar-thumb {
                background: rgba(96, 165, 250, 0.3);
                border-radius: 4px;
            }
            
            .status {
                padding: 12px 20px;
                border-radius: 8px;
                margin-bottom: 16px;
                font-weight: 500;
            }
            
            .status-starting { background: rgba(59, 130, 246, 0.2); color: #60a5fa; }
            .status-processing { background: rgba(168, 85, 247, 0.2); color: #a78bfa; }
            .status-complete { background: rgba(34, 197, 94, 0.2); color: #4ade80; }
            .status-error { background: rgba(239, 68, 68, 0.2); color: #f87171; }
            
            .result-section {
                margin-top: 16px;
                padding-top: 16px;
                border-top: 1px solid rgba(148, 163, 184, 0.1);
            }
            
            .result-label {
                color: #94a3b8;
                font-size: 0.85rem;
                text-transform: uppercase;
                margin-bottom: 8px;
                font-weight: 600;
            }
            
            .result-content {
                color: #cbd5e1;
                white-space: pre-wrap;
            }
            
            .grid {
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 30px;
            }
            
            @media (max-width: 968px) {
                .grid {
                    grid-template-columns: 1fr;
                }
                h1 {
                    font-size: 2.2rem;
                }
            }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>🤖 Autonomous Task Assistant</h1>
                <p class="subtitle">Intelligent agent that completes tasks using web browsing, code execution, and self-evaluation</p>
            </div>
            
            <div class="grid">
                <div class="card">
                    <h2>Execute Task</h2>
                    <form id="taskForm">
                        <div style="margin-bottom: 20px;">
                            <label>Task Description</label>
                            <textarea
                                id="taskInput"
                                placeholder="e.g., Find the top 5 Python web frameworks and their latest versions, then create a comparison table"
                                required
                            ></textarea>
                        </div>
                        
                        <div style="margin-bottom: 20px;">
                            <label>Success Criteria (Optional)</label>
                            <textarea
                                id="criteriaInput"
                                placeholder="e.g., Must include version numbers and GitHub stars for each framework"
                                rows="3"
                            ></textarea>
                        </div>
                        
                        <button type="submit" id="submitBtn">Start Task</button>
                    </form>
                </div>
                
                <div class="card">
                    <h2>Task Results</h2>
                    <div class="result-box" id="results">
                        <div style="color: #64748b; text-align: center; padding: 40px;">
                            Results will appear here...
                        </div>
                    </div>
                </div>
            </div>
            
            <div class="card">
                <h2>Example Tasks</h2>
                <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 16px;">
                    <div style="background: rgba(59, 130, 246, 0.1); padding: 16px; border-radius: 8px; cursor: pointer;" onclick="setTask(this.innerText)">
                        Find the latest Python version and save it to version.txt
                    </div>
                    <div style="background: rgba(168, 85, 247, 0.1); padding: 16px; border-radius: 8px; cursor: pointer;" onclick="setTask(this.innerText)">
                        Calculate the sum of numbers from 1 to 100 using Python
                    </div>
                    <div style="background: rgba(34, 197, 94, 0.1); padding: 16px; border-radius: 8px; cursor: pointer;" onclick="setTask(this.innerText)">
                        Research FastAPI features and create a summary file
                    </div>
                </div>
            </div>
        </div>
        
        <script>
            const form = document.getElementById('taskForm');
            const submitBtn = document.getElementById('submitBtn');
            const resultsDiv = document.getElementById('results');
            const taskInput = document.getElementById('taskInput');
            const criteriaInput = document.getElementById('criteriaInput');
            
            function setTask(task) {
                taskInput.value = task;
                taskInput.focus();
            }
            
            form.addEventListener('submit', async (e) => {
                e.preventDefault();
                
                const task = taskInput.value.trim();
                const criteria = criteriaInput.value.trim() || null;
                
                submitBtn.disabled = true;
                resultsDiv.innerHTML = '<div class="status status-starting">🚀 Starting task execution...</div>';
                
                const url = `/api/task/stream?task=${encodeURIComponent(task)}${criteria ? `&success_criteria=${encodeURIComponent(criteria)}` : ''}`;
                const eventSource = new EventSource(url);
                
                eventSource.onmessage = (event) => {
                    const data = JSON.parse(event.data);
                    
                    if (data.status === 'starting') {
                        resultsDiv.innerHTML = `<div class="status status-starting">🚀 ${data.message}</div>`;
                    }
                    else if (data.status === 'processing') {
                        resultsDiv.innerHTML += `<div class="status status-processing">⚙️ ${data.message}</div>`;
                    }
                    else if (data.status === 'complete') {
                        const result = data.result;
                        let html = `<div class="status status-complete">✅ Task ${result.complete ? 'Completed' : 'Incomplete'}</div>`;
                        
                        html += `<div class="result-section">`;
                        html += `<div class="result-label">Response</div>`;
                        html += `<div class="result-content">${result.final_response || 'No response'}</div>`;
                        html += `</div>`;
                        
                        html += `<div class="result-section">`;
                        html += `<div class="result-label">Evaluation</div>`;
                        html += `<div class="result-content">${result.evaluation || 'No evaluation'}</div>`;
                        html += `</div>`;
                        
                        html += `<div class="result-section">`;
                        html += `<div class="result-label">Stats</div>`;
                        html += `<div class="result-content">Iterations: ${result.iterations}</div>`;
                        html += `</div>`;
                        
                        resultsDiv.innerHTML = html;
                        eventSource.close();
                        submitBtn.disabled = false;
                    }
                    else if (data.status === 'error') {
                        resultsDiv.innerHTML = `<div class="status status-error">❌ Error: ${data.message}</div>`;
                        eventSource.close();
                        submitBtn.disabled = false;
                    }
                };
                
                eventSource.onerror = () => {
                    resultsDiv.innerHTML += `<div class="status status-error">❌ Connection error</div>`;
                    eventSource.close();
                    submitBtn.disabled = false;
                };
            });
        </script>
    </body>
    </html>
    """


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
