from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_agentchat.teams import RoundRobinGroupChat
import os
import arxiv
from typing import List,Dict,Generator
import arxiv
import asyncio
from autogen_core.models import ModelInfo
from gemini_client import GeminiChatCompletionClient
from dotenv import load_dotenv
load_dotenv()
def arxiv_search(query: str, max_results: int = 5) -> List[Dict]:
    """
    Searches arXiv for papers and returns a list of dictionaries with key details,
    including the published date.

    Args:
        query: The search query string (e.g., 'large language models').
        max_results: The maximum number of papers to retrieve.

    Returns:
        A list of dictionaries, where each dictionary represents a paper
        and contains its title, authors, URL, summary, and published date.
    """
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.SubmittedDate,
        sort_order=arxiv.SortOrder.Descending
    )

    results = []
    for paper in search.results():
        results.append({
            "title": paper.title,
            "authors": [author.name for author in paper.authors],
            "url": paper.entry_id,
            "summary": paper.summary,
            "published": paper.published.strftime("%Y-%m-%d")
        })
    return results

from autogen_core.models import ModelInfo





# Initialize Gemini client
open_brain = OpenAIChatCompletionClient(
    model='gpt-4o', # Or any other OpenAI model you prefer
    # model_info=ModelInfo(vision=True, function_calling=True, json_output=True, family="unknown", structured_output=True), # Include if necessary for your setup
    api_key=os.getenv('OPENAI_API_KEY') 
)

arxiv_researcher_agent=AssistantAgent(
    name='arxiv_agent',
    description='Create arxiv queries and retrieves candidate papers',
    model_client=open_brain,
    tools=[arxiv_search],
    system_message=(
    "Given a user topic, think of the best arXiv query. "
    "When the tool returns, choose exactly the number of papers requested "
    "and pass them as concise JSON to the summarizer."
    )

)




summarizer_agent=AssistantAgent(
    name='summarizer_agent',
    description='An agent which summarizes the result',
    model_client=open_brain,
    system_message=(
    "You are an expert researcher. When you receive the JSON list of "
    "papers, write a literature review style report in Markdown:\n"
    "1. Start with a 2–3 sentence introduction of the topic.\n"
    "2. Then include one bullet per paper with: title (as Markdown "
    "link), authors, the specific problem tackled, and its key "
    "contribution.\n"
    "3. Close with a single sentence takeaway."
    )
)

team=RoundRobinGroupChat(participants=[arxiv_researcher_agent,summarizer_agent],max_turns=2)

async def run_team():

    task='Conduct a literature review on topic-AI and return 5 papers'
    async for msg in team.run_stream(task=task):
        print(msg)
    




if __name__=="__main__":
    asyncio.run(run_team())


