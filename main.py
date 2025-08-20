from dotenv import load_dotenv
from typing import Annotated, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

load_dotenv()

llm = init_chat_model(
    "anthropic:claude-3-5-sonnet-latest"
)

# create state
class State(TypedDict):
    messages: Annotated[list, add_messages] #type list

# define graph
graph_builder = StateGraph(State)

# define nodes (modify state or check state)
def chatbot(state: State):
    # add to state dictionary
    return {"messages": [llm.invoke(state["messages"])]}

# add nodes to graph
graph_builder.add_node("chatbot", chatbot)

# define edges
graph_builder.add_edge(START, "chatbot")
graph_builder.add_edge("chatbot", END)

graph = graph_builder.compile()

# run graph
user_input = input("Enter a message: ")
state = graph.invoke({"messages": [{"role": "user", "content": user_input}]})

print(state["messages"][-1].content)
