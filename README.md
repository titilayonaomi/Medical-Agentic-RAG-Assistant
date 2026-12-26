# Medical Agentic RAG Assistant

## Project Overview
This project is an AI-powered medical information assistant built with Python, Gemini, LangChain, and Retrieval-Augmented Generation (RAG).

It retrieves relevant information from a local health guide and uses Gemini to generate helpful responses. It also uses tools for age calculation and web searches.

## Features
- Retrieves information from a local health guide.
- Generates responses using Google's Gemini model.
- Calculates a person's age from their date of birth.
- Searches the web for current information using Tavily.
- Provides general medical information and does not diagnose or prescribe medication.

## Technologies Used
- Python
- LangChain
- Google Gemini
- ChromaDB
- Tavily Search
- Retrieval-Augmented Generation (RAG)

## Project Structure
```text
Medical_Agentic_RAG/
├── Data/
│   └── health_guide.txt
├── medical_assistant.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Setup Instructions
1. Clone or download this repository.
2. Create and activate a Python virtual environment.
3. Install dependencies using:

   `pip install -r requirements.txt`

4. Create a `.env` file using `.env.example` as a guide.
5. Add your Gemini and Tavily API keys to `.env`.
6. Run the application:

   `python medical_assistant.py`

## Usage
Enter a health-related question in the terminal. The assistant retrieves relevant information, generates a response, and can use available tools when needed.

Type `exit` to stop the application.

## Disclaimer
This project provides general health information for educational purposes only. It is not a substitute for professional medical advice, diagnosis, or treatment.