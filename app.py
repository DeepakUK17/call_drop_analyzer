import streamlit as st
# Import the new functions from main_agent
from main_agent import initialize_components, create_and_run_rag_chain

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Agent-Based Call Drop Analysis",
    page_icon="📡",
    layout="wide"
)

# --- CACHING THE COMPONENTS ---
# Use Streamlit's cache to load the components only once
@st.cache_resource
def load_components():
    return initialize_components()

# --- MAIN APP INTERFACE ---
st.title("📡 AI-Powered Call Drop Analysis")
st.write("This tool uses Retrieval-Augmented Generation (RAG) to analyze telecom logs, identify root causes for call drops, and recommend solutions.")

# Load the components (this will run only once)
with st.spinner("Initializing AI components... This may take a few moments."):
    vector_store, llm = load_components()

st.success("AI components are ready!")

# --- USER INPUT AND CHAIN INTERACTION ---
st.header("Query the Network Logs")
user_query = st.text_input(
    "Enter your query about call drops (e.g., 'Why are call drops high in Hyderabad?')",
    placeholder="Ask about a region, tower, or specific issue..."
)

if st.button("Analyze"):
    if user_query:
        with st.spinner("Retrieving logs and generating analysis..."):
            try:
                # Call the new function to get a direct response
                response = create_and_run_rag_chain(vector_store, llm, user_query)
                
                # Display the output
                st.subheader("Analysis Report:")
                st.markdown(response)
                
            except Exception as e:
                st.error(f"An error occurred: {e}")
    else:
        st.warning("Please enter a query.")

# --- SIDEBAR INFORMATION ---
st.sidebar.title("About the Project")
st.sidebar.info(
    "This project demonstrates an AI system for automated root cause analysis of call drops in telecommunications. "
    "It uses Retrieval-Augmented Generation (RAG) and open-source tools."
)
st.sidebar.header("Technical Stack")
st.sidebar.markdown("""
- **Framework:** LangChain
- **LLM:** Flan-T5-Large (Hugging Face)
- **Embeddings:** all-MiniLM-L6-v2
- **Vector DB:** ChromaDB
- **Interface:** Streamlit
""")