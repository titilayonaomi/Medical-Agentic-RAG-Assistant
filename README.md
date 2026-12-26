# Medical Agentic RAG Assistant

## Project Overview

The Medical Agentic RAG Assistant is an AI-powered application developed with Python, Google Gemini, LangChain, and LangGraph.

The assistant provides general health information by retrieving relevant content from a local health guide. It also uses tools to calculate a person's age and search the web for additional information when needed.

The project demonstrates how Retrieval-Augmented Generation (RAG), AI agents, and tool calling can work together to provide helpful responses.

## Features

- **Document Retrieval:** Retrieves relevant information from a local health guide (`health_guide.txt`).
- **AI-Powered Responses:** Uses Google's Gemini model to generate responses.
- **Age Calculator:** Calculates a person's age from their date of birth.
- **Web Search:** Uses Tavily Search to find additional information when needed.
- **Agentic Tool Use:** Uses LangGraph to enable the AI agent to select and use available tools.
- **Health Safety:** Provides general health information and does not diagnose medical conditions or prescribe medication.

## Technologies Used

- Python
- LangChain
- LangGraph
- Google Gemini
- ChromaDB
- Tavily Search
- Retrieval-Augmented Generation (RAG)
- Vector Embeddings

## Project Structure

```text
Medical-Agentic-RAG-Assistant/
│
├── Data/
│   └── health_guide.txt
│
├── medical_assistant.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/titilayaonaomi/Medical-Agentic-RAG-Assistant.git
```

### 2. Navigate into the project folder

```bash
cd Medical-Agentic-RAG-Assistant
```

### 3. Create and activate a virtual environment

```bash
python -m venv venv
```

On Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install the required packages

```bash
pip install -r requirements.txt
```

### 5. Configure API keys

Create a `.env` file in the project folder using `.env.example` as a guide.

Add your API keys:

```text
GEMINI_API_KEY=your_gemini_api_key
TAVILY_API_KEY=your_tavily_api_key
```

Do not upload your actual `.env` file or API keys to GitHub.

### 6. Run the application

```bash
python medical_assistant.py
```

## Example Capabilities

The assistant can:

- Answer general questions using information retrieved from the health guide.
- Calculate age using a date of birth.
- Search the web for additional information when required.

## Disclaimer

This application is for educational and informational purposes only. It is not a substitute for professional medical advice, diagnosis, or treatment. Users should consult qualified healthcare professionals for personal medical concerns.

**Titilayo Naomi**

