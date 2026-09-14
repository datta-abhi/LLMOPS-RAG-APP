## Imports
from pathlib import Path
from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_chroma import Chroma

## langgraph imports
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Literal
from langchain_core.output_parsers import StrOutputParser

## load api keys
load_dotenv()

## params
LLM_MODEL = 'gpt-5-mini'
EMBEDDING_MODEL = 'text-embedding-3-small'
VECTOR_DIR = "./saved-embeddings"
COLLECTION_NAME = 'rag_demo'

# create LLM and embedding model
llm = ChatOpenAI(model= LLM_MODEL)
embedding_model = OpenAIEmbeddings(model = EMBEDDING_MODEL, dimensions=1024)

## retriver from existing vector store
vs = Chroma(collection_name= COLLECTION_NAME,
            embedding_function=embedding_model,
            persist_directory= VECTOR_DIR)
retriever = vs.as_retriever(seach_type = "similarity",
                           search_kwargs = {"k":3})

# Create Langgraph Workflow for RAG
class RAGState(TypedDict):
    query: str
    retrieved_docs: list[Document]
    context: str
    prompt: ChatPromptTemplate
    response: str

def retrieve(state: RAGState)-> dict:
    query = state['query']
    retrieved_docs = retriever.invoke(query)

    context = "\n\n".join([doc.page_content for doc in retrieved_docs])
    return {"retrieved_docs": retrieved_docs,
            "context": context}    

def augmentation(state: RAGState)-> dict:

    prompt = ChatPromptTemplate.from_messages([
        ("system",""" You are a helpful assistant. Answer the user query based
        on the given context only. If you do not allow the answer say I don't know. 
        Do not add any preamble to the response."""),
        ("human","context: {context}\nquery:{query}")
    ])
    return {"prompt": prompt}

def generation(state: RAGState)-> dict:
    query = state['query']
    context = state['context']
    prompt = state['prompt']

    rag_chain = prompt | llm | StrOutputParser()

    response = rag_chain.invoke({"context": context, "query": query})
    return {"response": response}

## Connect Graph
graph_builder = StateGraph(RAGState)

graph_builder.add_node("retrieve", retrieve)
graph_builder.add_node("augmentation",augmentation)
graph_builder.add_node("generation", generation)

# connect nodes
graph_builder.add_edge(START,"retrieve")
graph_builder.add_edge("retrieve","augmentation")
graph_builder.add_edge("augmentation","generation")
graph_builder.add_edge("generation",END)

# compile graph
graph = graph_builder.compile()
