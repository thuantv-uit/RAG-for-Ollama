from typing import Annotated, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_ollama.llms import OllamaLLM
from typing_extensions import TypedDict
import json
import re

# Khởi tạo mô hình Ollama
llm = OllamaLLM(model="llama3.2")

class State(TypedDict):
    messages: Annotated[list, add_messages]
    message_type: str | None
    result: dict | None

def classify_message(state: State):
    last_message = state["messages"][-1]
    prompt = [
        {
            "role": "system",
            "content": """Classify the user message as one of the following and return the result as JSON:
            {
                "message_type": "board" | "column" | "invite" | "unrelated"
            }
            - 'boardਮ
            - 'board': if it asks about creating, editing, or deleting a board (e.g., "Create a board named Project X with description Plan tasks")
            - 'column': if it asks about creating, editing, or deleting a column (e.g., "Add a column called To Do")
            - 'invite': if it asks about inviting users or managing user access (e.g., "Invite user@example.com to the board")
            - 'unrelated': if it is not related to board, column, or invite tasks (e.g., "What's the weather?")
            
            Examples:
            - Input: "Create a board named Sprint 1 with description Agile tasks" → {"message_type": "board"}
            - Input: "Add a column named In Progress" → {"message_type": "column"}
            - Input: "Invite john.doe@example.com" → {"message_type": "invite"}
            - Input: "How are you?" → {"message_type": "unrelated"}
            """
        },
        {"role": "user", "content": last_message.content}
    ]
    response = llm.invoke(prompt)
    try:
        result = json.loads(response)
        return {"message_type": result["message_type"]}
    except json.JSONDecodeError:
        return {"message_type": "unrelated"}

def router(state: State):
    message_type = state.get("message_type", "unrelated")
    return {"next": message_type}

def board_agent(state: State):
    last_message = state["messages"][-1]
    # Tiền xử lý để tìm title và description bằng regex
    title_match = re.search(r"(?:create|add|edit|update)\s+(?:a\s+)?board(?:\s+named|\s+called)?\s+([^\s].*?)(?:\s+with\s+description\s+(.+))?$", last_message.content, re.IGNORECASE)
    default_title = "Default Board"
    default_description = "Default description"
    
    if title_match:
        extracted_title = title_match.group(1).strip()
        extracted_description = title_match.group(2).strip() if title_match.group(2) else default_description
    else:
        extracted_title = default_title
        extracted_description = default_description

    prompt = [
        {
            "role": "system",
            "content": f"""Extract the title and description from the user message for creating or managing a board.
            Return the result as JSON:
            {{
                "task_type": "board",
                "details": {{
                    "title": "Extracted title or {default_title}",
                    "description": "Extracted description or {default_description}"
                }}
            }}
            Examples:
            - Input: "Create a board named Project X with description Plan tasks" → {{"task_type": "board", "details": {{"title": "Project X", "description": "Plan tasks"}}}}
            - Input: "Add a board called Sprint 1" → {{"task_type": "board", "details": {{"title": "Sprint 1", "description": "{default_description}"}}}}
            - Input: "Create a board" → {{"task_type": "board", "details": {{"title": "{default_title}", "description": "{default_description}"}}}}
            Use the provided title: "{extracted_title}" and description: "{extracted_description}" if valid, otherwise use defaults.
            """
        },
        {"role": "user", "content": last_message.content}
    ]
    response = llm.invoke(prompt)
    try:
        result = json.loads(response)
        return {"result": result}
    except json.JSONDecodeError:
        return {
            "result": {
                "task_type": "board",
                "details": {
                    "title": extracted_title,
                    "description": extracted_description
                }
            }
        }

def column_agent(state: State):
    last_message = state["messages"][-1]
    # Tiền xử lý để tìm title bằng regex
    title_match = re.search(r"(?:create|add|edit|update)\s+(?:a\s+)?column(?:\s+named|\s+called)?\s+([^\s].*)$", last_message.content, re.IGNORECASE)
    default_title = "Default Column"
    
    extracted_title = title_match.group(1).strip() if title_match else default_title

    prompt = [
        {
            "role": "system",
            "content": f"""Extract the title from the user message for creating or managing a column.
            Return the result as JSON:
            {{
                "task_type": "column",
                "details": {{
                    "title": "Extracted title or {default_title}"
                }}
            }}
            Examples:
            - Input: "Add a column named To Do" → {{"task_type": "column", "details": {{"title": "To Do"}}}}
            - Input: "Create a column called In Progress" → {{"task_type": "column", "details": {{"title": "In Progress"}}}}
            - Input: "Add a column" → {{"task_type": "column", "details": {{"title": "{default_title}"}}}}
            Use the provided title: "{extracted_title}" if valid, otherwise use default.
            """
        },
        {"role": "user", "content": last_message.content}
    ]
    response = llm.invoke(prompt)
    try:
        result = json.loads(response)
        return {"result": result}
    except json.JSONDecodeError:
        return {
            "result": {
                "task_type": "column",
                "details": {
                    "title": extracted_title
                }
            }
        }

def invite_agent(state: State):
    last_message = state["messages"][-1]
    # Tiền xử lý để tìm email bằng regex
    email_match = re.search(r"[\w\.-]+@[\w\.-]+\.\w+", last_message.content)
    default_email = "user@example.com"
    
    extracted_email = email_match.group(0) if email_match else default_email

    prompt = [
        {
            "role": "system",
            "content": f"""Extract the email from the user message for inviting a user.
            Return the result as JSON:
            {{
                "task_type": "invite",
                "details": {{
                    "email": "Extracted email or {default_email}"
                }}
            }}
            Examples:
            - Input: "Invite john.dçe@example.com to the board" → {{"task_type": "invite", "details": {{"email": "john.doe@example.com"}}}}
            - Input: "Add user jane@example.com" → {{"task_type": "invite", "details": {{"email": "jane@example.com"}}}}
            - Input: "Invite a user" → {{"task_type": "invite", "details": {{"email": "{default_email}"}}}}
            Use the provided email: "{extracted_email}" if valid, otherwise use default.
            """
        },
        {"role": "user", "content": last_message.content}
    ]
    response = llm.invoke(prompt)
    try:
        result = json.loads(response)
        return {"result": result}
    except json.JSONDecodeError:
        return {
            "result": {
                "task_type": "invite",
                "details": {
                    "email": extracted_email
                }
            }
        }

def unrelated_agent(state: State):
    return {"result": {}}

graph_builder = StateGraph(State)

graph_builder.add_node("classifier", classify_message)
graph_builder.add_node("router", router)
graph_builder.add_node("board", board_agent)
graph_builder.add_node("column", column_agent)
graph_builder.add_node("invite", invite_agent)
graph_builder.add_node("unrelated", unrelated_agent)

graph_builder.add_edge(START, "classifier")
graph_builder.add_edge("classifier", "router")

graph_builder.add_conditional_edges(
    "router",
    lambda state: state.get("next"),
    {"board": "board", "column": "column", "invite": "invite", "unrelated": "unrelated"}
)

graph_builder.add_edge("board", END)
graph_builder.add_edge("column", END)
graph_builder.add_edge("invite", END)
graph_builder.add_edge("unrelated", END)

graph = graph_builder.compile()

def run_chatbot():
    state = {"messages": [], "message_type": None, "result": None}

    while True:
        user_input = input("Message: ")
        if user_input.lower() == "exit":
            print("Bye")
            break

        state["messages"] = state.get("messages", []) + [
            {"role": "user", "content": user_input}
        ]

        state = graph.invoke(state)

        if state.get("result"):
            print(f"Assistant: {json.dumps(state['result'], indent=2, ensure_ascii=False)}")
        else:
            print("Assistant: {}")

if __name__ == "__main__":
    run_chatbot()