import streamlit as st
import chatbot
import pandas as pd

# Set up page layout and lovely visual UI
st.set_page_config(page_title="Strong NLP Chatbot", layout="centered", page_icon="💪")

st.title("💪 Strong NLP Chatbot (BM25 Engine)")
st.markdown("""
This upgraded chatbot uses the industry standard **BM25 Search Algorithm**, **Bigram Tokenization**, and **Levenshtein Distance Spell-Checking** natively from scratch without relying on external Machine Learning models.
""")

# Load Dataset & Strong Custom Models globally caching them
@st.cache_resource
def load_chatbot():
    questions, answers = chatbot.load_dataset("full_dataset.csv")
    df = pd.DataFrame({"Original Question": questions, "Answer Target": answers})
    return chatbot.BM25Retriever(questions, answers), df

try:
    retriever, df = load_chatbot()
except Exception as e:
    st.error(f"Error initializing chatbot engine: {e}")
    st.stop()
    
with st.expander("📚 View Expanded Knowledge Base Head"):
    st.dataframe(df.head(10))

# Initialize chat history memory for streamlit session continuity
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# React to user input and save session memory
if prompt := st.chat_input("Ask a technical question... (e.g. 'hw to fix a bug' to test spell checker)"):
    
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    intent = chatbot.detect_intent(prompt)
    
    # Custom NER Output to Side Bar
    entities = chatbot.extract_entities(prompt)
    if entities:
        st.sidebar.markdown(f"**Extracted NLP Entities (`spaCy` alternative natively):**\n```json\n{entities}\n```")
    
    if intent == "exit":
        response = "Goodbye! I hope I was able to assist you today natively!"
    elif intent == "greeting":
        response = "Hello there! I am powered by a native BM25 processor now. How can I help you?"
    else:
        # For simplicity memory context just uses current prompt right now since BM25 weighs documents
        answer, score = retriever.retrieve(prompt)
        response = f"{answer}\n\n*(BM25 Confidence Factor: {score:.2f})*"

    with st.chat_message("assistant"):
        st.markdown(response)
    
    st.session_state.messages.append({"role": "assistant", "content": response})
