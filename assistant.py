#!/usr/bin/env python
import asyncio
from agent import AutonomousAgent
import sys
from datetime import datetime


async def main():
    """Main CLI entry point"""
    if len(sys.argv) < 2:
        print("Usage: python assistant.py '<task>'")
        print("Example: python assistant.py 'Calculate 5 plus 5'")
        return
    
    task = sys.argv[1]
    success_criteria = sys.argv[2] if len(sys.argv) > 2 else None
    
    print("\n🤖 Autonomous Task Assistant")
    print("=" * 60)
    print(f"Task: {task}")
    print("=" * 60)
    print("\n⚙️  Initializing agent...")
    
    agent = AutonomousAgent()
    await agent.initialize()
    
    print("🚀 Starting task execution...\n")
    
    result = await agent.run_task(task, success_criteria)
    
    print("\n")
    print("=" * 60)
    print("📊 Task Results")
    print("=" * 60)
    print(f"Status: {'✅ Complete' if result['complete'] else '⚠️  Incomplete'}")
    print(f"Iterations: {result['iterations']}")
    print(f"\n📝 Response:\n{result['final_response']}")
    print(f"\n🔍 Evaluation:\n{result.get('evaluation', 'No evaluation')}")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
