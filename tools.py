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
        selected_tools=["read_file", "write_file", "list_directory", "copy_file", "move_file", "file_delete"]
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




@tool
def get_stock_price(symbol: str) -> str:
    """Get current stock price and info using Alpha Vantage.
    
    Args:
        symbol: Stock ticker symbol (e.g., 'AAPL', 'TSLA', 'GOOGL')
        
    Returns:
        Current price and key metrics
    """
    api_key = os.getenv("ALPHA_VANTAGE_API_KEY")
    if not api_key:
        return "Alpha Vantage API key not configured"
    
    try:
        import requests
        url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey={api_key}"
        response = requests.get(url, timeout=10)
        data = response.json()
        
        if "Global Quote" in data and data["Global Quote"]:
            quote = data["Global Quote"]
            price = quote.get("05. price", "N/A")
            change = quote.get("09. change", "N/A")
            change_pct = quote.get("10. change percent", "N/A")
            volume = quote.get("06. volume", "N/A")
            
            return f"{symbol} Stock: ${price} | Change: {change} ({change_pct}) | Volume: {volume}"
        else:
            return f"Could not fetch data for {symbol}. Error: {data.get('Note', data.get('Error Message', 'Unknown error'))}"
    except Exception as e:
        return f"Error fetching stock price: {str(e)}"


@tool
def get_crypto_price(symbol: str, market: str = "USD") -> str:
    """Get current cryptocurrency price using Alpha Vantage.
    
    Args:
        symbol: Crypto symbol (e.g., 'BTC', 'ETH', 'SOL')
        market: Market currency (default: USD)
        
    Returns:
        Current crypto price
    """
    api_key = os.getenv("ALPHA_VANTAGE_API_KEY")
    if not api_key:
        return "Alpha Vantage API key not configured"
    
    try:
        import requests
        url = f"https://www.alphavantage.co/query?function=CURRENCY_EXCHANGE_RATE&from_currency={symbol}&to_currency={market}&apikey={api_key}"
        response = requests.get(url, timeout=10)
        data = response.json()
        
        if "Realtime Currency Exchange Rate" in data:
            rate_data = data["Realtime Currency Exchange Rate"]
            rate = rate_data.get("5. Exchange Rate", "N/A")
            from_name = rate_data.get("2. From_Currency Name", symbol)
            to_name = rate_data.get("4. To_Currency Name", market)
            time = rate_data.get("6. Last Refreshed", "")
            
            return f"{from_name} ({symbol}): {rate} {market} | Updated: {time}"
        else:
            return f"Could not fetch {symbol} price. Error: {data.get('Note', data.get('Error Message', 'Unknown error'))}"
    except Exception as e:
        return f"Error fetching crypto price: {str(e)}"


@tool
def get_forex_rate(from_currency: str, to_currency: str) -> str:
    """Get current forex exchange rate using Alpha Vantage.
    
    Args:
        from_currency: Source currency code (e.g., 'USD', 'EUR')
        to_currency: Target currency code (e.g., 'INR', 'GBP')
        
    Returns:
        Current exchange rate
    """
    api_key = os.getenv("ALPHA_VANTAGE_API_KEY")
    if not api_key:
        return "Alpha Vantage API key not configured"
    
    try:
        import requests
        url = f"https://www.alphavantage.co/query?function=CURRENCY_EXCHANGE_RATE&from_currency={from_currency}&to_currency={to_currency}&apikey={api_key}"
        response = requests.get(url, timeout=10)
        data = response.json()
        
        if "Realtime Currency Exchange Rate" in data:
            rate_data = data["Realtime Currency Exchange Rate"]
            rate = rate_data.get("5. Exchange Rate", "N/A")
            time = rate_data.get("6. Last Refreshed", "")
            
            return f"1 {from_currency} = {rate} {to_currency} | Updated: {time}"
        else:
            return f"Could not fetch exchange rate. Error: {data.get('Note', data.get('Error Message', 'Unknown error'))}"
    except Exception as e:
        return f"Error fetching forex rate: {str(e)}"




@tool
def get_weather(city: str) -> str:
    """Get current weather for a city using OpenWeatherMap.
    
    Args:
        city: City name (e.g., 'London', 'New York', 'Tokyo')
        
    Returns:
        Current weather conditions
    """
    api_key = os.getenv("OPENWEATHER_API_KEY")
    if not api_key:
        return "OpenWeatherMap API key not configured"
    
    try:
        import requests
        url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric"
        response = requests.get(url, timeout=10)
        data = response.json()
        
        if data.get("cod") == 200:
            main = data["main"]
            weather = data["weather"][0]
            wind = data["wind"]
            
            temp = main.get("temp", "N/A")
            feels_like = main.get("feels_like", "N/A")
            humidity = main.get("humidity", "N/A")
            description = weather.get("description", "N/A")
            wind_speed = wind.get("speed", "N/A")
            
            return f"{city}: {description.title()} | Temp: {temp}°C (feels like {feels_like}°C) | Humidity: {humidity}% | Wind: {wind_speed} m/s"
        else:
            return f"Could not fetch weather for {city}. Error: {data.get('message', 'Unknown error')}"
    except Exception as e:
        return f"Error fetching weather: {str(e)}"


async def get_all_advanced_tools():
    """Get all available tools for the autonomous agent"""
    tools = []
    
    # Add file management tools
    tools.extend(get_file_management_tools())
    
    # Add Python execution
    tools.append(execute_python_code)
    
    # Add financial data tools (Alpha Vantage)
    if os.getenv("ALPHA_VANTAGE_API_KEY"):
        tools.extend([get_stock_price, get_crypto_price, get_forex_rate])
    
    # Add weather tool (OpenWeatherMap)
    if os.getenv("OPENWEATHER_API_KEY"):
        tools.append(get_weather)
    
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
