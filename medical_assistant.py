from langgraph.prebuilt import create_react_agent
from datetime import date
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
agent = create_react_agent(
    model=llm,
    tools=tools
)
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

    results = retriever.invoke(question)

    local_context = "\n".join(
        [result.page_content for result in results]
    )

    prompt = f"""
    You are a helpful medical information assistant.

    Use the health guide information below when relevant.
    Use calculate_age for age calculations.
    Use web search when current information is needed.

    Do not diagnose or prescribe medication.
    If the information is insufficient, say so.
    Encourage users to consult qualified healthcare professionals.

    User question: {question}

    Health guide information:
    {local_context}
    """
    try:
        result = agent.invoke({
            "messages": [("user", prompt)]
        })

        print("\n--- ASSISTANT RESPONSE ---")

        answer = result["messages"][-1].content

        if isinstance(answer, list):
            for item in answer:
                if item.get("type") == "text":
                    print(item.get("text", ""))
        else:
            print(answer)

    except Exception as e:
        print("Assistant unavailable:", e)
