from typing import Annotated, TypedDict, List, Any, Optional
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from datetime import datetime
import os

load_dotenv()


class AgentState(TypedDict):
    """State for the autonomous agent"""
    messages: Annotated[List[Any], add_messages]


class EvaluationResult(BaseModel):
    """Structured output from the evaluator"""
    feedback: str = Field(description="Detailed feedback on the work completed")
    task_complete: bool = Field(description="Whether the task is successfully completed")
    needs_user_input: bool = Field(description="Whether user clarification is needed")


class AutonomousAgent:
    """Advanced autonomous agent using LangGraph"""
    
    def __init__(self, model_name: str = "gpt-4o-mini"):
        self.model_name = model_name
        self.tools = []
        self.browser = None
        self.playwright = None
        self.worker_llm = None
        self.evaluator_llm = None
        self.graph = None
        self.task_description = ""
        self.success_criteria = ""
        
    async def initialize(self):
        """Initialize the agent and build the graph"""
        # Get advanced tools
        from tools import get_all_advanced_tools
        self.tools, self.browser, self.playwright = await get_all_advanced_tools()
        
        worker_llm = ChatOpenAI(model=self.model_name, temperature=0.4)
        self.worker_llm = worker_llm.bind_tools(self.tools)
        
        evaluator_llm = ChatOpenAI(model=self.model_name, temperature=0.1)
        self.evaluator_llm = evaluator_llm.with_structured_output(EvaluationResult)
        
        self.build_graph()
        
    def worker_node(self, state: AgentState) -> dict:
        """Worker node - executes the task using available tools"""
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Count iterations
        iteration = sum(1 for msg in state["messages"] if isinstance(msg, AIMessage))
        
        system_prompt = f"""You are an intelligent autonomous agent that solves tasks step-by-step.

TASK: {self.task_description}
SUCCESS CRITERIA: {self.success_criteria}
CURRENT TIME: {current_time}
ITERATION: {iteration}/15

AVAILABLE TOOLS:
- search_web(query): Google search for current info, prices, news
- get_stock_price(symbol): Real-time stock prices (AAPL, TSLA, etc.)
- get_crypto_price(symbol): Real-time crypto prices (BTC, ETH, etc.)
- get_forex_rate(from, to): Currency exchange rates (USD to INR, etc.)
- get_weather(city): Current weather conditions for any city
- wikipedia(query): Look up facts and information
- python_repl: Interactive Python execution
- execute_python_code(code): Run Python calculations
- File tools: read_file, write_file, list_directory, copy_file, move_file, file_delete

CRITICAL THINKING RULES:
1. PLAN FIRST - Think about what steps you need:
   Example: "I need Bitcoin price → Calculate 2M/price → Report answer"

2. USE TOOLS SMARTLY:
   - Browse web ONCE for each piece of data you need
   - If browse fails, try ONE different site, then move on
   - NEVER browse the same site twice
   - After getting data, USE IT immediately

3. MULTI-STEP TASKS:
   Step 1: Get required data (browse web if needed)
   Step 2: Process data (use Python for calculations)
   Step 3: Provide clear answer

4. KNOW WHEN TO STOP:
   - If you browsed 3-4 sites and can't find data → estimate or state limitation
   - If you have data → calculate and answer immediately
   - Don't keep trying endlessly

5. EXAMPLE REASONING (Bitcoin question):
   "I need current Bitcoin price. Let me browse coinbase.com → Found: $95,000/BTC
   → Now calculate: 2,000,000 / 95,000 = 21.05 BTC
   → Answer: You can buy approximately 21 Bitcoins"

RESPOND WITH YOUR THINKING + ACTION:
- First line: State your plan/reasoning
- Then: Take ONE appropriate action (browse OR calculate OR answer)
- If you have enough info → provide final answer WITHOUT more browsing
"""

        messages = [SystemMessage(content=system_prompt)] + state["messages"]
        response = self.worker_llm.invoke(messages)
        
        return {"messages": [response]}
    
    def should_evaluate(self, state: AgentState) -> str:
        """Route to evaluation when no tools are called OR max iterations reached"""
        last_message = state["messages"][-1]
        
        # Count how many times worker has been called
        worker_calls = sum(1 for msg in state["messages"] if isinstance(msg, AIMessage))
        
        # FORCE evaluation after 15 worker iterations to prevent infinite loops
        if worker_calls >= 15:
            return "evaluate"
        
        # If the last message has tool calls, route to tools
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            return "tools"
        
        # Otherwise evaluate
        return "evaluate"
    
    def evaluator_node(self, state: AgentState) -> dict:
        """Evaluator node - checks if task is complete"""
        # Get the last substantive message from the worker
        last_ai_message = None
        for msg in reversed(state["messages"]):
            if isinstance(msg, AIMessage) and msg.content and not msg.content.startswith("[Evaluator]"):
                last_ai_message = msg.content
                break
        
        if not last_ai_message:
            return {
                "messages": [AIMessage(content="[Evaluator] No response to evaluate. Stopping task.")],
                "_task_complete": True,  # Force stop
                "_needs_input": False,
                "_eval_feedback": "Task stopped - no valid response generated."
            }
        
        # Check iteration count - if too many, force completion
        worker_calls = sum(1 for msg in state["messages"] if isinstance(msg, AIMessage))
        if worker_calls >= 15:
            return {
                "messages": [AIMessage(content="[Evaluator] Maximum iterations reached. Stopping task with current best attempt.")],
                "_task_complete": True,  # Force stop after 15 iterations
                "_needs_input": False,
                "_eval_feedback": f"Reached maximum iterations ({worker_calls}). Task stopped with: {last_ai_message[:200]}"
            }
        
        eval_prompt = f"""Evaluate if this response completes the task successfully.

Task: {self.task_description}
Success criteria: {self.success_criteria}
Current iteration: {worker_calls}/15

Assistant's response: {last_ai_message}

Be LENIENT - if the assistant provided a reasonable answer or attempted to solve the task, mark task_complete=True.
Mark task_complete=False ONLY if the answer is completely wrong or irrelevant.
Set needs_user_input=True if clarification is needed.
"""

        eval_result = self.evaluator_llm.invoke([HumanMessage(content=eval_prompt)])
        
        # Add evaluation feedback
        feedback_message = AIMessage(content=f"[Evaluator] {eval_result.feedback}")
        
        return {
            "messages": [feedback_message],
            "_task_complete": eval_result.task_complete,
            "_needs_input": eval_result.needs_user_input,
            "_eval_feedback": eval_result.feedback
        }
    
    def route_after_evaluation(self, state: AgentState) -> str:
        """Route based on evaluation results"""
        # Check if we stored completion status
        task_complete = state.get("_task_complete", False)
        needs_input = state.get("_needs_input", False)
        
        if task_complete or needs_input:
            return "end"
        return "worker"
    
    def build_graph(self):
        """Build the LangGraph state machine"""
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("worker", self.worker_node)
        workflow.add_node("tools", ToolNode(tools=self.tools))
        workflow.add_node("evaluator", self.evaluator_node)
        
        # Conditional edge from worker: if tool_calls exist, go to tools; otherwise evaluate
        workflow.add_conditional_edges(
            "worker",
            self.should_evaluate,
            {"tools": "tools", "evaluate": "evaluator"}
        )
        
        # After tools execute, always go back to worker
        workflow.add_edge("tools", "worker")
        
        # After evaluation, either continue working or end
        workflow.add_conditional_edges(
            "evaluator",
            self.route_after_evaluation,
            {"worker": "worker", "end": END}
        )
        
        # Start with worker
        workflow.add_edge(START, "worker")
        
        self.graph = workflow.compile()
    
    async def run_task(self, task: str, success_criteria: str = None) -> dict:
        """Execute a task autonomously"""
        if not self.graph:
            self.initialize()
        
        if not success_criteria:
            success_criteria = "Provide a clear, accurate, and complete answer to the task"
        
        # Store task info for worker/evaluator to access
        self.task_description = task
        self.success_criteria = success_criteria
        
        initial_state = {
            "messages": [HumanMessage(content=task)]
        }
        
        final_state = await self.graph.ainvoke(
            initial_state,
            config={"recursion_limit": 250}  # Very high limit for complex tasks
        )
        
        # Extract workflow steps for transparency (with tool outputs!)
        workflow_steps = []
        for idx, msg in enumerate(final_state["messages"]):
            # Capture tool calls (what the agent wants to do)
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                for tool_call in msg.tool_calls:
                    workflow_steps.append({
                        "step": len(workflow_steps) + 1,
                        "type": "tool_use",
                        "tool": tool_call.get("name", "unknown"),
                        "args": str(tool_call.get("args", ""))[:100],
                        "result": None  # Will be filled by next ToolMessage
                    })
            
            # Capture tool responses (what the tool returned)
            elif hasattr(msg, "content") and hasattr(msg, "tool_call_id"):
                # This is a ToolMessage - contains the tool's output
                if workflow_steps and workflow_steps[-1]["result"] is None:
                    # Truncate long outputs but show key info
                    result_preview = str(msg.content)[:300]
                    workflow_steps[-1]["result"] = result_preview
            
            # Capture evaluations
            elif isinstance(msg, AIMessage) and msg.content and isinstance(msg.content, str):
                if "[Evaluator]" in msg.content:
                    workflow_steps.append({
                        "step": len(workflow_steps) + 1,
                        "type": "evaluation",
                        "content": msg.content.replace("[Evaluator] ", "")
                    })
        
        # Find final response (last non-evaluator AI message)
        final_response = ""
        for msg in reversed(final_state["messages"]):
            if isinstance(msg, AIMessage) and msg.content and not msg.content.startswith("[Evaluator]"):
                final_response = msg.content
                break
        
        result = {
            "task": task,
            "success_criteria": success_criteria,
            "complete": final_state.get("_task_complete", False),
            "needs_input": final_state.get("_needs_input", False),
            "iterations": len([m for m in final_state["messages"] if isinstance(m, AIMessage)]),
            "final_response": final_response,
            "evaluation": final_state.get("_eval_feedback", ""),
            "workflow": workflow_steps
        }
        
        return result
