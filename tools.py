from langchain_core.tools import tool
from playwright.async_api import async_playwright
import subprocess
import os
from pathlib import Path
from typing import Optional, List

@tool
async def browse_web(url: str) -> str:
    """Browse a website and extract its main text content.
    
    Args:
        url: The URL to visit
        
    Returns:
        The main text content of the page
    """
    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            page = await browser.new_page()
            await page.goto(url, wait_until="domcontentloaded", timeout=15000)
            
            content = await page.evaluate("""() => {
                const article = document.querySelector('article') || 
                               document.querySelector('main') || 
                               document.body;
                return article ? article.innerText.slice(0, 3000) : '';
            }""")
            
            await browser.close()
            return f"Content from {url}:\n{content}"
    except Exception as e:
        return f"Error browsing {url}: {str(e)}"


@tool
def execute_python(code:str) -> str:
    """Execute Python code in a safe environment and return the output.
    
    Args:
        code: Python code to execute
        
    Returns:
        The output from executing the code
    """
    try:
        result = subprocess.run(
            ["python", "-c", code],
            capture_output=True,
            text=True,
            timeout=10,
            check=False
        )
        
        output = result.stdout if result.stdout else result.stderr
        return output if output else "Code executed successfully with no output"
    except subprocess.TimeoutExpired:
        return "Error: Code execution timed out (10s limit)"
    except Exception as e:
        return f"Error executing code: {str(e)}"


@tool
def write_file(filename: str, content: str, directory: str = "outputs") -> str:
    """Write content to a file.
    
    Args:
        filename: Name of the file
        content: Content to write
        directory: Directory to save the file (default: outputs)
        
    Returns:
        Confirmation message with file path
    """
    try:
        output_dir = Path(directory)
        output_dir.mkdir(exist_ok=True)
        
        file_path = output_dir / filename
        file_path.write_text(content)
        
        return f"Successfully wrote to {file_path}"
    except Exception as e:
        return f"Error writing file: {str(e)}"


@tool
def read_file(filename: str, directory: str = "outputs") -> str:
    """Read content from a file.
    
    Args:
        filename: Name of the file
        directory: Directory containing the file (default: outputs)
        
    Returns:
        File content or error message
    """
    try:
        file_path = Path(directory) / filename
        if not file_path.exists():
            return f"Error: File {file_path} not found"
            
        content = file_path.read_text()
        return f"Content of {filename}:\n{content}"
    except Exception as e:
        return f"Error reading file: {str(e)}"


@tool
def list_files(directory: str = "outputs") -> str:
    """List all files in a directory.
    
    Args:
        directory: Directory to list (default: outputs)
        
    Returns:
        List of files
    """
    try:
        dir_path = Path(directory)
        if not dir_path.exists():
            return f"Directory {directory} does not exist"
            
        files = [f.name for f in dir_path.iterdir() if f.is_file()]
        if not files:
            return f"No files in {directory}"
            
        return f"Files in {directory}:\n" + "\n".join(f"- {f}" for f in files)
    except Exception as e:
        return f"Error listing files: {str(e)}"


def get_all_tools():
    """Get all available tools for the agent."""
    return [browse_web, execute_python, write_file, read_file, list_files]
