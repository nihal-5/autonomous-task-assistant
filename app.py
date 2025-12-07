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
    await agent.initialize()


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
    """Stream task execution with LIVE real-time progress updates"""
    
    # Set default success criteria outside try block
    if not success_criteria:
        success_criteria = "Provide a clear, accurate, and complete answer to the task"
    
    async def generate():
        try:
            yield f"data: {json.dumps({'status': 'starting', 'message': '🚀 Starting task...'})}\n\n"
            await asyncio.sleep(0.2)
            
            # Set agent task info
            agent.task_description = task
            agent.success_criteria = success_criteria
            
            from langchain_core.messages import HumanMessage
            initial_state = {
                "messages": [HumanMessage(content=task)]
            }
            
            iteration = 0
            # Stream live events as graph executes!
            async for event in agent.graph.astream(
                initial_state,
                config={"recursion_limit": 250}
            ):
                iteration += 1
                
                # Send updates for each node
                for node_name, node_output in event.items():
                    if node_name == "worker":
                        yield f"data: {json.dumps({'status': 'processing', 'message': f'🤖 Agent thinking (step {iteration})...'})}\n\n"
                    elif node_name == "tools":
                        # Show which tool is running
                        if "messages" in node_output and node_output["messages"]:
                            for msg in node_output["messages"]:
                                if hasattr(msg, "name"):
                                    yield f"data: {json.dumps({'status': 'processing', 'message': f'🔧 Using: {msg.name}'})}\n\n"
                    elif node_name == "evaluator":
                        yield f"data: {json.dumps({'status': 'processing', 'message': '🔍 Checking results...'})}\n\n"
                
                await asyncio.sleep(0.15)  # Smooth updates
            
            # Final invocation to get complete state with workflow
            final_state = await agent.graph.ainvoke(initial_state, config={"recursion_limit": 250})
            
            # Build result object
            workflow_steps = []
            for msg in final_state["messages"]:
                if hasattr(msg, "tool_calls") and msg.tool_calls:
                    for tool_call in msg.tool_calls:
                        workflow_steps.append({
                            "step": len(workflow_steps) + 1,
                            "type": "tool_use",
                            "tool": tool_call.get("name", "unknown"),
                            "args": str(tool_call.get("args", ""))[:100],
                            "result": None
                        })
                elif hasattr(msg, "content") and hasattr(msg, "tool_call_id"):
                    if workflow_steps and workflow_steps[-1]["result"] is None:
                        workflow_steps[-1]["result"] = str(msg.content)[:300]
            
            # Find final response
            final_response = ""
            for msg in reversed(final_state["messages"]):
                if hasattr(msg, "content") and isinstance(msg.content, str) and not msg.content.startswith("[Evaluator]"):
                    final_response = msg.content
                    break
            
            result = {
                "task": task,
                "success_criteria": success_criteria,
                "complete": final_state.get("_task_complete", True),
                "needs_input": final_state.get("_needs_input", False),
                "iterations": iteration,
                "final_response": final_response,
                "evaluation": final_state.get("_eval_feedback", "Task completed"),
                "workflow": workflow_steps
            }
            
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
    """Get the dashboard HTML with modern, professional design"""
    # ... (keeping existing dashboard HTML - it's already good)
    # Reading from current file
    return open(__file__.replace("app.py", "dashboard.html")).read() if Path(__file__.replace("app.py", "dashboard.html")).exists() else """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Autonomous Task Assistant</title>
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
        <style>
            :root {
                --navy: #0a192f;
                --light-navy: #112240;
                --lightest-navy: #1e3a5f;
                --slate: #8892b0;
                --light-slate: #a8b2d1;
                --lightest-slate: #ccd6f6;
               --white: #e6f1ff;
                --green: #64ffda;
                --green-tint: rgba(100, 255, 218, 0.1);
            }
            
            * {
                margin: 0;
                padding: 0;
                box-sizing: border-box;
            }
            
            body {
                font-family: 'Inter', -apple-system, system-ui, sans-serif;
                background: var(--navy);
                color: var(--slate);
                line-height: 1.6;
                padding: 20px;
            }
            
            .container {
                max-width: 1400px;
                margin: 0 auto;
            }
            
            header {
                margin-bottom: 50px;
                border-bottom: 1px solid var(--lightest-navy);
                padding-bottom: 30px;
            }
            
            h1 {
                color: var(--lightest-slate);
                font-size: 2.5rem;
                font-weight: 700;
                margin-bottom: 10px;
                letter-spacing: -0.5px;
            }
            
            h1 .highlight {
                color: var(--green);
            }
            
            .subtitle {
                color: var(--slate);
                font-size: 1.1rem;
                font-weight: 400;
            }
            
            .content-grid {
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 30px;
                margin-bottom: 30px;
            }
            
            .card {
                background: var(--light-navy);
                border: 1px solid var(--lightest-navy);
                border-radius: 8px;
                padding: 30px;
            }
            
            .card h2 {
                color: var(--lightest-slate);
                font-size: 1.3rem;
                font-weight: 600;
                margin-bottom: 20px;
                display: flex;
                align-items: center;
            }
            
            .card h2::before {
                content: '';
                height: 20px;
                width: 3px;
                background: var(--green);
                margin-right: 12px;
            }
            
            label {
                display: block;
                color: var(--light-slate);
                font-weight: 500;
                font-size: 0.95rem;
                margin-bottom: 8px;
            }
            
            textarea {
                width: 100%;
                background: var(--navy);
                border: 1px solid var(--lightest-navy);
                border-radius: 6px;
                padding: 14px;
                color: var(--lightest-slate);
                font-family: 'Inter', sans-serif;
                font-size: 0.95rem;
                resize: vertical;
                min-height: 100px;
                transition: border-color 0.2s ease;
            }
            
            textarea:focus {
                outline: none;
                border-color: var(--green);
            }
            
            textarea::placeholder {
                color: var(--slate);
                opacity: 0.6;
            }
            
            .input-group {
                margin-bottom: 20px;
            }
            
            button {
                background: var(--green-tint);
                color: var(--green);
                border: 1px solid var(--green);
                padding: 12px 28px;
                border-radius: 6px;
                font-size: 0.95rem;
                font-weight: 600;
                cursor: pointer;
                transition: all 0.2s ease;
                font-family: 'Inter', sans-serif;
            }
            
            button:hover {
                background: var(--green);
                color: var(--navy);
                transform: translateY(-2px);
            }
            
            button:disabled {
                opacity: 0.5;
                cursor: not-allowed;
                transform: none;
            }
            
            .result-box {
                background: var(--navy);
                border: 1px solid var(--lightest-navy);
                border-radius: 6px;
                padding: 20px;
                min-height: 300px;
                max-height: 500px;
                overflow-y: auto;
                font-size: 0.9rem;
            }
            
            .result-box::-webkit-scrollbar {
                width: 8px;
            }
            
            .result-box::-webkit-scrollbar-track {
                background: var(--navy);
            }
            
            .result-box::-webkit-scrollbar-thumb {
                background: var(--lightest-navy);
                border-radius: 4px;
            }
            
            .status {
                padding: 10px 16px;
                border-radius: 4px;
                margin-bottom: 12px;
                font-weight: 500;
                border-left: 3px solid;
            }
            
            .status-starting {
                background: rgba(100, 255, 218, 0.1);
                border-color: var(--green);
                color: var(--green);
            }
            
            .status-processing {
                background: rgba(136, 146, 176, 0.1);
                border-color: var(--slate);
                color: var(--light-slate);
            }
            
            .status-complete {
                background: rgba(100, 255, 218, 0.1);
                border-color: var(--green);
                color: var(--green);
            }
            
            .status-error {
                background: rgba(255, 82, 82, 0.1);
                border-color: #ff5252;
                color: #ff5252;
            }
            
            .result-section {
                margin-top: 16px;
                padding-top: 16px;
                border-top: 1px solid var(--lightest-navy);
            }
            
            .result-label {
                color: var(--green);
                font-size: 0.8rem;
                text-transform: uppercase;
                letter-spacing: 0.5px;
                font-weight: 600;
                margin-bottom: 8px;
            }
            
            .result-content {
                color: var(--light-slate);
                white-space: pre-wrap;
                line-height: 1.6;
            }
            
            .examples {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
                gap: 16px;
            }
            
            .example-card {
                background: var(--navy);
                border: 1px solid var(--lightest-navy);
                padding: 16px;
                border-radius: 6px;
                cursor: pointer;
                transition: all 0.2s ease;
                border-left: 3px solid transparent;
            }
            
            .example-card:hover {
                border-left-color: var(--green);
                transform: translateX(4px);
                background: var(--light-navy);
            }
            
            .workflow-container {
                margin-top: 20px;
                display: none;
            }
            
            .workflow-container.show {
                display: block;
            }
            
            .workflow-step {
                background: var(--navy);
                border: 1px solid var(--lightest-navy);
                border-left: 3px solid var(--green);
                padding: 16px;
                margin-bottom: 12px;
                border-radius: 4px;
            }
            
            .workflow-step-header {
                display: flex;
                align-items: center;
                margin-bottom: 8px;
            }
            
            .workflow-step-number {
                background: var(--green-tint);
                color: var(--green);
                width: 28px;
                height: 28px;
                border-radius: 50%;
                display: flex;
                align-items: center;
                justify-content: center;
                font-weight: 600;
                font-size: 0.85rem;
                margin-right: 12px;
            }
            
            .workflow-step-type {
                color: var(--green);
                font-weight: 600;
                text-transform: uppercase;
                font-size: 0.75rem;
                letter-spacing: 0.5px;
            }
            
            .workflow-step-content {
                color: var(--light-slate);
                padding-left: 40px;
                font-size: 0.9rem;
            }
            
            @media (max-width: 968px) {
                .content-grid {
                    grid-template-columns: 1fr;
                }
                
                h1 {
                    font-size: 2rem;
                }
            }
        </style>
    </head>
    <body>
        <div class="container">
            <header>
                <h1><span class="highlight">Autonomous</span> Task Assistant</h1>
                <p class="subtitle">AI agent with web browsing, code execution, and self-evaluation</p>
            </header>
            
            <div class="content-grid">
                <div class="card">
                    <h2>Execute Task</h2>
                    <form id="taskForm">
                        <div class="input-group">
                            <label>Task Description</label>
                            <textarea
                                id="taskInput"
                                placeholder="What do you want the agent to do?"
                                required
                            ></textarea>
                        </div>
                        
                        <div class="input-group">
                            <label>Success Criteria (Optional)</label>
                            <textarea
                                id="criteriaInput"
                                placeholder="What defines success?"
                                rows="2"
                            ></textarea>
                        </div>
                        
                        <button type="submit" id="submitBtn">Start Task</button>
                    </form>
                </div>
                
                <div class="card">
                    <h2>Results</h2>
                    <div class="result-box" id="results">
                        <div style="color: var(--slate); opacity: 0.6; text-align: center; padding: 40px;">
                            Results will appear here
                        </div>
                    </div>
                </div>
            </div>
            
            <div id="workflowSection" class="card workflow-container">
                <h2>Workflow Transparency</h2>
                <div id="workflowSteps"></div>
            </div>
            
            <div class="card">
                <h2>Example Tasks</h2>
                <div class="examples">
                    <div class="example-card" onclick="setTask(this.innerText)">
                        Calculate sum of 1 to 100 using Python
                    </div>
                    <div class="example-card" onclick="setTask(this.innerText)">
                        What is 200 USD in INR today?
                    </div>
                    <div class="example-card" onclick="setTask(this.innerText)">
                        Find Python's latest version and save to file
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
            const workflowSection = document.getElementById('workflowSection');
            const workflowSteps = document.getElementById('workflowSteps');
            
            function setTask(task) {
                taskInput.value = task;
                taskInput.focus();
            }
            
            function renderWorkflow(workflow) {
                if (!workflow || workflow.length === 0) return;
                
                workflowSteps.innerHTML = '';
                workflow.forEach(step => {
                    const stepDiv = document.createElement('div');
                    stepDiv.className = 'workflow-step';
                    
                    let content = '';
                    if (step.type === 'tool_use') {
                        content = `
                            <div class="workflow-step-header">
                                <div class="workflow-step-number">${step.step}</div>
                                <div class="workflow-step-type">Tool: ${step.tool}</div>
                            </div>
                            <div class="workflow-step-content">
                                <strong>Input:</strong> ${step.args || 'No args'}<br>
                                ${step.result ? `<strong>Extracted:</strong> ${step.result}` : '<em>Processing...</em>'}
                            </div>
                        `;
                    } else if (step.type === 'evaluation') {
                        content = `
                            <div class="workflow-step-header">
                                <div class="workflow-step-number">${step.step}</div>
                                <div class="workflow-step-type">Evaluation</div>
                            </div>
                            <div class="workflow-step-content">${step.content}</div>
                        `;
                    }
                    
                    stepDiv.innerHTML = content;
                    workflowSteps.appendChild(stepDiv);
                });
                
                workflowSection.classList.add('show');
            }
            
            form.addEventListener('submit', async (e) => {
                e.preventDefault();
                
                const task = taskInput.value.trim();
                const criteria = criteriaInput.value.trim() || null;
                
                submitBtn.disabled = true;
                resultsDiv.innerHTML = '<div class="status status-starting">🚀 Starting...</div>';
                workflowSection.classList.remove('show');
                
                const url = `/api/task/stream?task=${encodeURIComponent(task)}${criteria ? `&success_criteria=${encodeURIComponent(criteria)}` : ''}`;
                const eventSource = new EventSource(url);
                
                eventSource.onmessage = (event) => {
                    const data = JSON.parse(event.data);
                    
                    if (data.status === 'starting' || data.status === 'processing') {
                        resultsDiv.innerHTML += `<div class="status status-processing">${data.message}</div>`;
                        // Auto-scroll to bottom
                        resultsDiv.scrollTop = resultsDiv.scrollHeight;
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
                        
                        if (result.workflow) {
                            renderWorkflow(result.workflow);
                        }
                        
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
