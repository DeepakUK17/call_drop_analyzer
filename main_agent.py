import os
os.environ["HF_HOME"] = "D:/CALL_DROP_ANALYZER/hf_cache"

import pandas as pd
from langchain.docstore.document import Document
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.llms.huggingface_pipeline import HuggingFacePipeline
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
import torch
from transformers import pipeline

# --- 1. DATA PREPARATION ---
def prepare_data(filepath="data/telecom_logs.csv"):
    df = pd.read_csv(filepath)
    documents = []
    for _, row in df.iterrows():
        text = (
            f"Log Entry: In {row['Region']} at Tower {row['Tower_ID']} on {row['Date']}, "
            f"there were {row['Call_Drops']} call drops. Signal strength was {row['Signal_Strength']} dBm, "
            f"congestion level was {row['Congestion_Level']}, and handoff failure rate was {row['Handoff_Failure']}%. "
            f"Notes: {row['Notes']}."
        )
        metadata = {"region": row['Region'], "tower_id": row['Tower_ID'], "date": row['Date']}
        documents.append(Document(page_content=text, metadata=metadata))
    return documents

# --- 2. VECTOR STORE CREATION ---
def create_vector_store(documents):
    embedding_function = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = Chroma.from_documents(documents=documents, embedding=embedding_function)
    return vector_store

# --- 3. CREATE A SIMPLER RAG CHAIN (INSTEAD OF AN AGENT) ---
# This function will now run the entire process for a given query.
def create_and_run_rag_chain(vector_store, llm_model, query):
    print("Step A: Retrieving relevant documents...")
    # Retrieve the top 3 most relevant log snippets for the user's query
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    docs = retriever.get_relevant_documents(query)
    
    # If no documents are found, return a clear message
    if not docs:
        return "No relevant log data found for your query. Please try a different query."
        
    # Combine the content of the retrieved documents into a single context string
    context = "\n\n".join([doc.page_content for doc in docs])

    # This is a more direct prompt, instructing the LLM to act as an analyst
    prompt_template = """
    You are an expert Telecommunications Network Analyst AI.
    Your task is to analyze the provided network log data and generate a concise report.
    
    Use the following log data as your context:
    --- CONTEXT ---
    {context}
    --- END CONTEXT ---
    
    Based *only* on the context provided, answer the following question.
    Question: {question}

    Format your final answer as a report with these three sections:
    **Observation:** [State the key data points you found in the logs.]
    **Root Cause:** [Deduce the most likely root cause based on the data.]
    **Suggested Resolution:** [Provide a numbered list of 2-3 clear, actionable recommendations.]
    """

    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    
    # Use a simple LLMChain instead of a complex agent
    llm_chain = LLMChain(prompt=prompt, llm=llm_model)
    
    print("Step B: Generating response from LLM...")
    # Run the chain with the retrieved context and original question
    result = llm_chain.invoke({"context": context, "question": query})
    
    return result['text']

# --- MAIN INITIALIZATION FUNCTION ---
# This now only initializes the components needed for the chain.
def initialize_components():
    print("Step 1: Preparing data...")
    documents = prepare_data()

    print("Step 2: Creating vector store...")
    vector_store = create_vector_store(documents)

    print("Step 3: Initializing lightweight LLM...")
    generator = pipeline(
        "text2text-generation",
        model="google/flan-t5-large",
        torch_dtype=torch.bfloat16,
        device=0 if torch.cuda.is_available() else -1
    )
    llm = HuggingFacePipeline(pipeline=generator)

    print("Initialization Complete! Components are ready.")
    return vector_store, llm