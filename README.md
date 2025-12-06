# Autonomous Task Assistant

An intelligent AI agent that autonomously completes complex tasks using web browsing, code execution, and self-evaluation.

## Overview

This system uses LangGraph to create an autonomous agent that can:
- Break down complex tasks into actionable steps
- Browse the web and extract information
- Write and execute Python code
- Self-evaluate its work against success criteria
- Request clarification when needed

## Features

- **Autonomous Execution**: Agent works independently until task completion
- **Web Automation**: Built-in browser for research and data gathering
- **Code Execution**: Safe Python environment for computations
- **Self-Evaluation**: Quality checks before delivering results
- **Interactive Dashboard**: Real-time visualization of agent progress
- **Task History**: Track completed tasks and results

## Quick Start

### Prerequisites
- Python 3.11+
- Node.js 18+ (for Playwright)
- OpenAI API key

### Installation

```bash
# Clone repository
git clone https://github.com/nihal-5/autonomous-task-assistant.git
cd autonomous-task-assistant

# Install dependencies
pip install -r requirements.txt
playwright install chromium

# Configure environment
cp .env.example .env
# Add your OPENAI_API_KEY to .env
```

### Usage

**Web Dashboard:**
```bash
python app.py
```
Visit http://localhost:8000

**CLI:**
```bash
python assistant.py "Research the top 5 AI conferences in 2024"
```

## Architecture

The system uses a multi-agent architecture:

1. **Worker Agent**: Executes tasks using available tools
2. **Evaluator Agent**: Validates if success criteria are met
3. **Tool System**: Provides capabilities (web, code, files)

### State Machine Flow

```
User Request → Worker → Tools → Evaluator → Success/Feedback Loop
```

## Example Tasks

```python
# Web research
"Find the top 3 Python web frameworks and their latest versions"

# Data analysis
"Calculate the average of numbers 1-100 and explain the formula"

# File operations
"Create a CSV file with sample customer data (5 rows)"

# Combined task
"Research latest FastAPI features and create a comparison table"
```

## Technology Stack

- **LangGraph**: Agent workflow orchestration
- **OpenAI GPT-4**: Language model
- **Playwright**: Web browser automation
- **FastAPI**: Web backend
- **React**: Modern UI (or specify your choice)

## Configuration

Edit `.env` file:
```
OPENAI_API_KEY=your_key_here
MODEL=gpt-4o-mini
TEMPERATURE=0.7
```

## Development

```bash
# Run tests
pytest

# Format code
black .

# Type checking
mypy .
```

## Contributing

Contributions welcome! Please read CONTRIBUTING.md first.

## License

MIT License

## Author

Built by [nihal-5](https://github.com/nihal-5)

## Acknowledgments

Inspired by advanced agentic AI patterns and LangGraph capabilities.
