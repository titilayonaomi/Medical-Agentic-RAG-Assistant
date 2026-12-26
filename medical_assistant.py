from datetime import date
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_tavily import TavilySearch

# Load environment variables
load_dotenv()
tavily_api_key = os.getenv("TAVILY_API_KEY")
web_search = TavilySearch(max_results=3)

api_key = os.getenv("GEMINI_API_KEY")

# Load the Gemini model
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=api_key
)

# Load health document
loader = TextLoader("Data/health_guide.txt", encoding="utf-8")
documents = loader.load()

# Split document into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = text_splitter.split_documents(documents)

# Create embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=api_key
)

# Store chunks in Chroma
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="chroma_db"
)

# Create retriever
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
@tool
def calculate_age(date_of_birth: str) -> str:
    """
    Calculate a person's age using their date of birth.
    Use the date format YYYY-MM-DD.
    """

    try:
        birth_date = date.fromisoformat(date_of_birth)
        today = date.today()

        if birth_date > today:
            return "Error: Date of birth cannot be in the future."

        age = today.year - birth_date.year

        if (today.month, today.day) < (birth_date.month, birth_date.day):
            age -= 1

        return f"The person's age is {age} years."

    except ValueError:
        return "Invalid date. Please use YYYY-MM-DD."
tools = [calculate_age, web_search]
llm_with_tools = llm.bind_tools(tools)
print(calculate_age.invoke({"date_of_birth": "1995-06-15"}))

# Interactive medical assistant
print("\nMEDICAL INFORMATION ASSISTANT")
print("Type 'exit' to stop.")

while True:
    question = input("\nAsk a health question: ").strip()

    if question.lower() == "exit":
        print("Thank you for using the assistant.")
        break

    if not question:
        print("Please enter a question.")
        continue

    print("\n--- LOCAL DOCUMENT RESULTS ---")

    results = retriever.invoke(question)

    local_context = "\n".join(
        [result.page_content for result in results]
    )

    print(local_context if local_context else "No relevant information found.")

    print("\n--- GEMINI MEDICAL ASSISTANT ---")

    prompt = f"""
    You are an agentic medical information assistant.

    You have access to two tools:
    1. calculate_age: You MUST use this tool when someone asks
       for an age calculation or provides a date of birth.
       Use YYYY-MM-DD format.
    2. Web search: Use the web search tool when current
       information or external information is needed.

    Use the health guide information to answer relevant
    health questions.

    Do not diagnose or prescribe medication.

    User question: {question}

    Health guide information:
    {local_context}
    """

    try:
        response = llm_with_tools.invoke(prompt)
        if response.tool_calls:
            messages = [("user", prompt), response]

            tool_map = {tool.name: tool for tool in tools}

            for tool_call in response.tool_calls:
                selected_tool = tool_map[tool_call["name"]]
                result = selected_tool.invoke(tool_call["args"])

                print(f"\nTool used: {tool_call['name']}")
                print("Tool result:", result)

                messages.append(
                    ToolMessage(
                        content=str(result),
                        tool_call_id=tool_call["id"]
                    )
                )

            final_response = llm.invoke(messages)

        else:
            final_response = response

        print("\nAssistant response:")

        if isinstance(final_response.content, list):
            for item in final_response.content:
                if item.get("type") == "text":
                    print(item.get("text", ""))
        else:
            print(final_response.content)

    except Exception as e:
        print("Gemini response unavailable:", e)
