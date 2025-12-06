import asyncio
import sys
from agent import AutonomousAgent
from dotenv import load_dotenv

load_dotenv()


async def main():
    """CLI interface for the autonomous assistant"""
    if len(sys.argv) < 2:
        print("Usage: python assistant.py \"Your task here\"")
        print("\nExample:")
        print('  python assistant.py "Find the Python latest version and save it to a file"')
        return
    
    task = " ".join(sys.argv[1:])
    
    print(f"\n🤖 Autonomous Task Assistant")
    print(f"{'=' * 60}")
    print(f"Task: {task}")
    print(f"{'=' * 60}\n")
    
    agent = AutonomousAgent()
    
    print("⚙️  Initializing agent...")
    agent.initialize()
    
    print("🚀 Starting task execution...\n")
    
    result = await agent.run_task(task)
    
    print(f"\n{'=' * 60}")
    print(f"📊 Task Results")
    print(f"{'=' * 60}")
    print(f"Status: {'✅ Complete' if result['complete'] else '⚠️  Incomplete'}")
    print(f"Iterations: {result['iterations']}")
    print(f"\n📝 Response:\n{result['final_response']}")
    print(f"\n🔍 Evaluation:\n{result['evaluation']}")
    print(f"{'=' * 60}\n")
    
    if result['needs_input']:
        print("💬 The agent needs your input to continue.")


if __name__ == "__main__":
    asyncio.run(main())
