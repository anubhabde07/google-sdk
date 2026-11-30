from google.adk.agents.llm_agent import Agent
from google.adk.models.lite_llm import LiteLlm
from google.adk.tools.langchain_tool import LangchainTool
from google.genai import types

from langchain_tavily import TavilySearch
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

def get_current_time(timezone: str) -> dict:
    """Get the current date and time in a given time zone.

    Use this whenever the user asks what time or date it is somewhere.

    Args:
        timezone: An IANA time zone name, e.g. "Asia/Kolkata",
            "America/New_York" or "Europe/London".

    Returns:
        A dict with "status" ("success" or "error"). On success it also has
        "timezone", "date", "time" and "weekday". On error it has "error_message".
    """
    try:
        now = datetime.now(ZoneInfo(timezone))
    except ZoneInfoNotFoundError:
        return {
            "status": "error",
            "error_message": f"Unknown time zone '{timezone}'. Use an IANA name like 'Asia/Kolkata'.",
        }
        
    return {
        "status": "success",
        "timezone": timezone,
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M"),
        "weekday": now.strftime("%A"),
    }



tavily_tool = LangchainTool(
    tool=TavilySearch(max_results=5, topic="general")
)




root_agent = Agent(
    model=LiteLlm(model="openai/gpt-4o-mini"),
    name='clock_agent',
    description=(
        "A helpful AI assistant that can search the web using "
        "Tavily and provide accurate current date and time "
        "information for locations worldwide."
    ),
    instruction=(
        "Answer user questions accurately.\n"
        "- Use the Tavily search tool for current information, "
        "detailed research, and fact-checking.\n"
        "- Use get_current_time whenever the user asks for "
        "the current time or date in any location.\n"
        "- Convert city and country names into valid IANA timezones "
        "before calling get_current_time.\n"
        "- For Indian cities such as Bhubaneswar, Mumbai, Delhi, "
        "and Kolkata, use Asia/Kolkata.\n"
        "- For London, use Europe/London.\n"
        "- For New York, use America/New_York.\n"
        "- Never guess the current time. Always call the time tool.\n"
        "- If a tool returns an error, explain the actual error "
        "instead of inventing a result.\n"
        "- Cite sources when you use search results."
    ),
    tools=[tavily_tool, get_current_time],
    generate_content_config=types.GenerateContentConfig(
        tool_config=types.ToolConfig(
            include_server_side_tool_invocations=True
        ),
    )
)
