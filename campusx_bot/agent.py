from google.adk.agents.llm_agent import Agent
from google.adk.models.lite_llm import LiteLlm
from google.adk.tools.langchain_tool import LangchainTool
from langchain_tavily import TavilySearch


# Create langchain tool for Tavily search
tavily_search = TavilySearch(
    max_results=5,
    topic="general",
)

# Wrap it so ADK can use it as a tool
tavily_tool = LangchainTool(tool=tavily_search)




root_agent = Agent(
    model=LiteLlm(model="openai/gpt-4o-mini"),
    name='root_agent',
    description='A helpful assistant for user questions.',
    instruction='Answer user questions to the best of your knowledge',
    tools=[tavily_tool]
)
