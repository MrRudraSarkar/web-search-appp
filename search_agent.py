from google import genai
from google.genai import types
from dotenv import load_dotenv
from ddgs import DDGS
import os

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

def search_web(query: str) -> str:
    '''Searches the web and returns results for a given query'''
    try:
        ddgs = DDGS()
        results = ddgs.text(query, max_results=5)

        if not results:
            return "No results found"
        
        formatted = ""
        for i, result in enumerate(results, start=1):
            formatted+= f"Result {i}:\n"
            formatted+= f"Title: {result['title']}\n"
            formatted+= f"URL: {result['href']}\n"
            formatted+= f"Summary: {result['body']}\n\n"

        return formatted
    except Exception as e:
        return f"Search error{str(e)}"
    
# --- Tool Description ---
search_tool = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="search_web",
            description="Searches the internet for real time information. Use this whenever the user asks about current events, news, facts, or anything that requires up to date information.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "query": types.Schema(
                        type=types.Type.STRING,
                        description="The search query to look up. Example: 'latest AI news 2024'"
                    )
                },
                required=["query"]
            )
        )
    ]
)

# --- Agent Loop ---
def run_agent(user_message):
    print(f"\nYou: {user_message}")

    messages = [
        types.Content(
            role="user",
            parts=[types.Part(text=user_message)]
        )
    ]

    while True:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=messages,
            config=types.GenerateContentConfig(tools=[search_tool])
        )

        candidate = response.candidates[0]
        messages.append(candidate.content)

        has_tool_call = any(
            part.function_call is not None for part in candidate.content.parts
        )

        if not has_tool_call:
            print(f"\nGemini: {response.text}")
            break

        for part in candidate.content.parts:
            if part.function_call is not None:
                tool_name = part.function_call.name
                tool_args = dict(part.function_call.args)

                print(f"\n[Agent is searching for: {tool_args.get('query')}]")

                tool_result = search_web(**tool_args)

                print(f"[Search complete - {len(tool_result)} characters returned]")

                messages.append(
                    types.Content(
                        role="tool",
                        parts=[
                                types.Part(
                                    function_response=types.FunctionResponse(
                                    name=tool_name,
                                    response={"result": tool_result}
                                )
                            )
                        ]
                    )
                )

# --- Test it ---
#run_agent("What are the latest developments in AI this week?")
run_agent("What is the current population of India?")
run_agent("Who won the most recent FIFA World Cup?")