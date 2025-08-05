# AI-Powered Personal Task Assistant (Backend Focus)

## Project Overview

This project develops the backend for an AI-driven task management assistant using LangChain for conversational processing and LangGraph for workflow automation. It processes natural language inputs to create, categorize, and manage tasks with memory for personalization. Features include reminders, state transitions, and feedback for ambiguous inputs.

The backend is designed for practical use, such as managing daily schedules in locations like Hata, Uttar Pradesh. UI development is excluded for now to focus solely on core logic.

## Tech Stack

- Core Libraries: LangChain, LangGraph
- Language Model: OpenAI API or a local LLM (e.g., Hugging Face model)
- Storage: SQLite or JSON for task data and memory
- Other Tools: Python 3.8+, pip for dependencies

## Installation and Setup

Follow these initial steps to set up the backend:

[✅] - Install all necessary packages like langchain, langgraph, sqlite3, and any LLM dependencies (e.g., openai) using `pip install langchain langgraph sqlite3 openai`
[✅] - Setup the packages and start initializing the model by creating a Python script (e.g., main.py), importing the libraries, and loading your LLM (e.g., from langchain_openai import ChatOpenAI)
[✅] - Create a .env file for environment variables, such as your OPENAI_API_KEY
[✅] - Test the basic setup by running a simple script to ensure imports work without errors

## Development Checkpoints

Use this checklist to build the backend incrementally. Each item represents a milestone for the backend logic. Focus on testing and integration without UI components.

### Task Input and Parsing

[ ] - Set up a basic LangChain chain with a prompt template for parsing user inputs (e.g., "Extract task: {user_input}")
[ ] - Test parsing with sample inputs like "Remind me to buy groceries tomorrow at 5 PM" and handle variations in dates or priorities
[ ] - Add error handling for incomplete or invalid inputs, outputting structured data like JSON with task details

### Task Categorization

[] - Build a classification chain in LangChain using prompts or rules to assign categories (e.g., work, personal, urgent)
[] - Define categories and test with tasks like "Finish report by Friday" to ensure accurate assignment
[] - Add a fallback category like "uncategorized" for ambiguous cases and refine for better accuracy
[] - Integrate with parsing by categorizing tasks right after extraction

### Workflow Automation with LangGraph

[] - Define graph nodes for task states (e.g., pending, in-progress, completed) and edges for transitions in LangGraph
[] - Add logic for state changes, such as marking tasks as completed, and automate reminders for overdue items
[] - Test workflows with sample tasks, including simulations of overdue scenarios

### Memory for Personalization

[] - Set up LangChain memory (e.g., ConversationBufferMemory) to store task history and user preferences
[] - Implement recall logic to suggest options based on patterns (e.g., "Saturday" for shopping)
[] - Test with repeated interactions to confirm data persistence using storage like SQLite

### Feedback Loop

[] - Add conditional logic in LangChain to detect ambiguity in inputs (e.g., unclear times or details)
[] - Design prompts for follow-up questions like "Did you mean 5 PM tomorrow?"
[] - Test multi-turn conversations to ensure the loop resolves issues effectively

## Usage and Testing

[] - Run the backend script (e.g., `python main.py`) and test with inputs like "Schedule meeting next Monday" via console or function calls
[] - Implement unit tests for each feature using tools like pytest, covering edge cases like invalid dates
[] - Debug with logging to track issues in LangChain chains or LangGraph workflows
[] - Iterate based on testing: Refine prompts, fix bugs, and ensure robust backend functionality

## Bonus Enhancements

[] - Integrate a calendar API (e.g., Google Calendar) for task syncing
[] - Add multilingual support (e.g., for Hindi inputs) to improve accessibility

This backend-focused README provides a structured path for development. Once complete, you'll have a solid foundation for the assistant's core logic! If you need code examples for any checkpoint, let me know.

Sources
