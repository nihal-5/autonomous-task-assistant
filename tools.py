from playwright.async_api import async_playwright
from langchain_community.agent_toolkits import PlayWrightBrowserToolkit
from langchain_core.tools import tool
from langchain_community.agent_toolkits import FileManagementToolkit
from langchain_community.tools.wikipedia.tool import WikipediaQueryRun
from langchain_experimental.tools import PythonREPLTool
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain_community.utilities.wikipedia import WikipediaAPIWrapper
from dotenv import load_dotenv
import os

load_dotenv()

# Initialize services
serper = GoogleSerperAPIWrapper() if os.getenv("SERPER_API_KEY") else None


async def get_playwright_tools():
    """Get advanced Playwright browser tools"""
    playwright = await async_playwright().start()
    browser = await playwright.chromium.launch(headless=True)
    toolkit = PlayWrightBrowserToolkit.from_browser(async_browser=browser)
    return toolkit.get_tools(), browser, playwright


def get_file_management_tools():
    """Get comprehensive file management tools"""
    toolkit = FileManagementToolkit(
        root_dir="outputs",
        selected_tools=["read_file", "write_file", "list_directory", "copy_file", "move_file", "delete_file"]
    )
    return toolkit.get_tools()


def get_search_tool():
    """Get Google search tool"""
    if not serper:
        return None
    
    @tool
    def search_web(query: str) -> str:
        """Search the web using Google. Use this for current information, news, prices, facts.
        
        Args:
            query: The search query
            
        Returns:
            Search results with snippets and links
        """
        try:
            results = serper.run(query)
            return f"Search results for '{query}':\n{results}"
        except Exception as e:
            return f"Search failed: {str(e)}"
    
    return search_web


def get_wikipedia_tool():
    """Get Wikipedia lookup tool"""
    wikipedia = WikipediaAPIWrapper()
    return WikipediaQueryRun(api_wrapper=wikipedia)


def get_python_repl_tool():
    """Get interactive Python REPL tool"""
    return PythonREPLTool()


@tool
def execute_python_code(code: str) -> str:
    """Execute Python code and return output. Use for calculations, data processing, algorithms.
    
    Args:
        code: Python code to execute
        
    Returns:
        Output from the code execution
    """
    import subprocess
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


async def get_all_advanced_tools():
    """Get all available tools for the autonomous agent"""
    tools = []
    
    # Add file management tools
    tools.extend(get_file_management_tools())
    
    # Add Python execution
    tools.append(execute_python_code)
    
    # Add search if API key available
    search_tool = get_search_tool()
    if search_tool:
        tools.append(search_tool)
    
    # Add Wikipedia
    tools.append(get_wikipedia_tool())
    
    # Add Python REPL
    tools.append(get_python_repl_tool())
    
    # Get Playwright browser tools (advanced)
    try:
        playwright_tools, browser, playwright = await get_playwright_tools()
        tools.extend(playwright_tools)
        return tools, browser, playwright
    except Exception as e:
        print(f"Playwright tools unavailable: {e}")
        return tools, None, None
