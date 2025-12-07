from typing import Annotated, TypedDict, List, Any, Optional
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from datetime import datetime
from tools import get_all_tools
import os

load_dotenv()


class AgentState(TypedDict):
    """State for the autonomous agent"""
    messages: Annotated[List[Any], add_messages]
    task_description: str
    success_criteria: str
    evaluator_feedback: Optional[str]
    task_complete: bool
    needs_user_input: bool
    iteration_count: int


class EvaluationResult(BaseModel):
    """Structured output from the evaluator"""
    feedback: str = Field(description="Detailed feedback on the work completed")
    task_complete: bool = Field(description="Whether the task is successfully completed")
    needs_user_input: bool = Field(description="Whether user clarification is needed")


class AutonomousAgent:
    """Advanced autonomous agent using LangGraph"""
    
    def __init__(self, model_name: str = "gpt-4o-mini"):
        self.model_name = model_name
        self.tools = get_all_tools()
        self.worker_llm = None
        self.evaluator_llm = None
        self.graph = None
        self.max_iterations = int(os.getenv("MAX_TURNS", "30"))
        
    def initialize(self):
        """Initialize the agent and build the graph"""
        worker_llm = ChatOpenAI(model=self.model_name, temperature=0.7)
        self.worker_llm = worker_llm.bind_tools(self.tools)
        
        evaluator_llm = ChatOpenAI(model=self.model_name, temperature=0.3)
        self.evaluator_llm = evaluator_llm.with_structured_output(EvaluationResult)
        
        self.build_graph()
        
    def worker_node(self, state: AgentState) -> dict:
        """Worker node - executes the task using available tools"""
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        system_prompt = f"""You are an autonomous AI assistant that completes tasks independently.

Current task: {state['task_description']}

Success criteria: {state['success_criteria']}

You have access to these tools:
- browse_web: Visit websites and extract content
- execute_python: Run Python code for calculations or data processing
- write_file: Save content to files
- read_file: Read existing files
- list_files: See what files exist

Current date/time: {current_time}

Work on the task step by step. Use tools as needed. When finished, provide your final answer.
"""

        if state.get("evaluator_feedback"):
            system_prompt += f"\n\nPrevious attempt feedback: {state['evaluator_feedback']}\nPlease address this feedback and try again."

        messages = [SystemMessage(content=system_prompt)] + state["messages"]
        response = self.worker_llm.invoke(messages)
        
        return {"messages": [response], "iteration_count": state["iteration_count"] + 1}
    
    def should_continue(self, state: AgentState) -> str:
        """Decide whether to use tools or evaluate"""
        last_message = state["messages"][-1]
        
        if state["iteration_count"] >= self.max_iterations:
            return "evaluate"
            
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            return "tools"
        return "evaluate"
    
    def evaluator_node(self, state: AgentState) -> dict:
        """Evaluator node - checks if task is complete"""
        last_message = state["messages"][-1]
        
        conversation_history = "\n".join([
            f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content}"
            for m in state["messages"] if hasattr(m, "content") and m.content
        ])
        
        eval_prompt = f"""Evaluate if the assistant completed this task successfully.

Task: {state['task_description']}
Success criteria: {state['success_criteria']}

Conversation:
{conversation_history}

Assistant's latest response: {last_message.content}

Provide detailed feedback. Mark task_complete=True only if the success criteria are truly met.
Set needs_user_input=True if the assistant needs clarification or is stuck.
"""

        eval_result = self.evaluator_llm.invoke([HumanMessage(content=eval_prompt)])
        
        return {
            "evaluator_feedback": eval_result.feedback,
            "task_complete": eval_result.task_complete,
            "needs_user_input": eval_result.needs_user_input,
            "messages": [AIMessage(content=f"[Evaluator] {eval_result.feedback}")]
        }
    
    def route_after_evaluation(self, state: AgentState) -> str:
        """Route based on evaluation results"""
        if state["task_complete"] or state["needs_user_input"]:
            return "end"
        return "worker"
    
    
    def build_graph(self):
        """Build the LangGraph state machine"""
        workflow = StateGraph(AgentState)
        
        workflow.add_node("worker", self.worker_node)
        workflow.add_node("tools", ToolNode(tools=self.tools))
        workflow.add_node("evaluator", self.evaluator_node)
        
        workflow.add_conditional_edges(
            "worker",
            self.should_continue,
            {"tools": "tools", "evaluate": "evaluator"}
        )
        
        # After tools finish, go back to worker for another iteration
        workflow.add_edge("tools", "worker")
        
        workflow.add_conditional_edges(
            "evaluator",
            self.route_after_evaluation,
            {"worker": "worker", "end": END}
        )
        
        workflow.add_edge(START, "worker")
        
        self.graph = workflow.compile()
    
    async def run_task(self, task: str, success_criteria: str = None) -> dict:
        """Execute a task autonomously"""
        if not self.graph:
            self.initialize()
        
        if not success_criteria:
            success_criteria = "Provide a clear, accurate, and complete answer to the task"
        
        initial_state = {
            "messages": [HumanMessage(content=task)],
            "task_description": task,
            "success_criteria": success_criteria,
            "evaluator_feedback": None,
            "task_complete": False,
            "needs_user_input": False,
            "iteration_count": 0
        }
        
        final_state = await self.graph.ainvoke(
            initial_state,
            config={"recursion_limit": 100}  # Higher limit for complex tasks
        )
        
        # Extract workflow steps for transparency
        workflow_steps = []
        for idx, msg in enumerate(final_state["messages"]):
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                for tool_call in msg.tool_calls:
                    workflow_steps.append({
                        "step": len(workflow_steps) + 1,
                        "type": "tool_use",
                        "tool": tool_call.get("name", "unknown"),
                        "args": str(tool_call.get("args", ""))[:100]
                    })
            elif isinstance(msg, AIMessage) and msg.content and isinstance(msg.content, str):
                if "[Evaluator]" in msg.content:
                    workflow_steps.append({
                        "step": len(workflow_steps) + 1,
                        "type": "evaluation",
                        "content": msg.content.replace("[Evaluator] ", "")
                    })
        
        result = {
            "task": task,
            "success_criteria": success_criteria,
            "complete": final_state["task_complete"],
            "needs_input": final_state["needs_user_input"],
            "iterations": final_state["iteration_count"],
           "final_response": final_state["messages"][-2].content if len(final_state["messages"]) >= 2 else "",
            "evaluation": final_state["evaluator_feedback"],
            "workflow": workflow_steps
        }
        
        return result
