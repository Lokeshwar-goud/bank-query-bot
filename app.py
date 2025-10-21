# ===================================================================
# BANK QUERY BOT - STREAMLIT APP
# File: app.py
# ===================================================================

import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import nltk
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
import warnings
import time
warnings.filterwarnings('ignore')

# Page Configuration
st.set_page_config(
    page_title="Bank Query Bot",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
    <style>
    .main {
        background-color: #f0f4f8;
    }
    .stTextInput > div > div > input {
        background-color: white;
        border-radius: 10px;
    }
    .chat-message {
        padding: 1.5rem;
        border-radius: 10px;
        margin-bottom: 1rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        color: #1a1a1a !important;
    }
    .user-message {
        background-color: #e3f2fd;
        border-left: 5px solid #2196f3;
        color: #1a1a1a !important;
    }
    .bot-message {
        background-color: #f1f8e9;
        border-left: 5px solid #4caf50;
        color: #1a1a1a !important;
    }
    .chat-message strong {
        color: #1a1a1a !important;
    }
    .chat-message small {
        color: #424242 !important;
    }
    .sidebar .sidebar-content {
        background-color: #ffffff;
    }
    h1 {
        color: #1976d2;
    }
    .stButton > button {
        background-color: #1976d2;
        color: white;
        border-radius: 8px;
        padding: 0.5rem 2rem;
        font-weight: bold;
    }
    .stButton > button:hover {
        background-color: #1565c0;
    }
    </style>
""", unsafe_allow_html=True)

# Download required NLTK data
@st.cache_resource
def download_nltk_data():
    """Download required NLTK data"""
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt', quiet=True)
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords', quiet=True)
    try:
        nltk.data.find('corpora/wordnet')
    except LookupError:
        nltk.download('wordnet', quiet=True)
    try:
        nltk.download('omw-1.4', quiet=True)
    except:
        pass
    try:
        nltk.download('punkt_tab', quiet=True)
    except:
        pass

download_nltk_data()

# Initialize preprocessing tools
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    """Preprocess text for TF-IDF matching"""
    text = text.lower()
    tokens = word_tokenize(text)
    tokens = [lemmatizer.lemmatize(word) for word in tokens
              if word.isalnum() and word not in stop_words]
    return ' '.join(tokens)

# Load models and data
@st.cache_resource
def load_models():
    """Load all required models and data"""
    try:
        # Load chatbot system
        with open('chatbot_system.pkl', 'rb') as f:
            chatbot_system = pickle.load(f)
        
        # Load sentence transformer model
        sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        return chatbot_system, sentence_model
    except Exception as e:
        st.error(f"❌ Error loading models: {str(e)}")
        st.info("Please ensure all required files (chatbot_system.pkl) are in the app directory.")
        return None, None

# Response functions
def get_response_tfidf(user_query, chatbot_system, threshold=0.3):
    """Get response using TF-IDF method"""
    df = chatbot_system['dataframe']
    vectorizer = chatbot_system['tfidf_vectorizer']
    tfidf_matrix = chatbot_system['tfidf_matrix']
    
    processed_query = preprocess_text(user_query)
    query_vector = vectorizer.transform([processed_query])
    similarities = cosine_similarity(query_vector, tfidf_matrix).flatten()
    best_match_idx = similarities.argmax()
    best_similarity = similarities[best_match_idx]
    
    if best_similarity > threshold:
        return {
            'answer': df['Answers'].iloc[best_match_idx],
            'similarity': best_similarity,
            'category': df['Category'].iloc[best_match_idx],
            'method': 'TF-IDF'
        }
    else:
        return {
            'answer': "I'm sorry, I don't have information about that specific query. I can help you with:\n\n• **Account Balance** - Check balance, view transactions\n• **Money Transfer** - NEFT, RTGS, IMPS, UPI transfers\n• **Loans** - Personal, home, car, education loans\n• **Credit Cards** - Apply, benefits, charges\n• **ATM Services** - Locations, withdrawal limits\n• **Account Opening** - New account, account types\n• **Customer Service** - Contact details, complaints\n• **Interest Rates** - FD, RD, savings, loan rates\n\nPlease ask me about any of these topics!",
            'similarity': 0.0,
            'category': 'unknown',
            'method': 'TF-IDF'
        }

def get_response_transformer(user_query, chatbot_system, sentence_model, threshold=0.5):
    """Get response using Sentence Transformer method"""
    df = chatbot_system['dataframe']
    question_embeddings = chatbot_system['question_embeddings']
    
    query_embedding = sentence_model.encode([user_query], convert_to_numpy=True)
    similarities = cosine_similarity(query_embedding, question_embeddings).flatten()
    best_match_idx = similarities.argmax()
    best_similarity = similarities[best_match_idx]
    
    if best_similarity > threshold:
        return {
            'answer': df['Answers'].iloc[best_match_idx],
            'similarity': best_similarity,
            'category': df['Category'].iloc[best_match_idx],
            'method': 'Sentence Transformer'
        }
    else:
        return {
            'answer': "I'm sorry, I don't have information about that specific query. I can help you with:\n\n• **Account Balance** - Check balance, view transactions\n• **Money Transfer** - NEFT, RTGS, IMPS, UPI transfers\n• **Loans** - Personal, home, car, education loans\n• **Credit Cards** - Apply, benefits, charges\n• **ATM Services** - Locations, withdrawal limits\n• **Account Opening** - New account, account types\n• **Customer Service** - Contact details, complaints\n• **Interest Rates** - FD, RD, savings, loan rates\n\nPlease ask me about any of these topics!",
            'similarity': 0.0,
            'category': 'unknown',
            'method': 'Sentence Transformer'
        }

def main():
    """Main Streamlit application"""
    
    # Header
    col1, col2, col3 = st.columns([1, 3, 1])
    with col2:
        st.title("🏦 Bank Query Chatbot")
        st.markdown("**Your 24/7 Virtual Banking Assistant**")
    
    st.markdown("---")
    
    # Load models
    with st.spinner("Loading AI models..."):
        chatbot_system, sentence_model = load_models()
    
    if chatbot_system is None or sentence_model is None:
        st.error("Failed to load models. Please check if all required files are present.")
        return
    
    # Initialize session state
    if 'messages' not in st.session_state:
        st.session_state.messages = []
        # Add welcome message
        st.session_state.messages.append({
            'role': 'bot',
            'content': "👋 Hello! I'm your Bank Query Bot. I can help you with:\n\n• Account Balance\n• Money Transfers\n• Loans\n• Credit Cards\n• ATM Services\n• Account Opening\n• Customer Service\n• Interest Rates\n\nWhat would you like to know today?",
            'category': 'welcome',
            'similarity': 1.0
        })
    
    if 'method' not in st.session_state:
        st.session_state.method = 'Sentence Transformer'
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # Method selection
        method = st.selectbox(
            "Select NLP Method:",
            ["Sentence Transformer", "TF-IDF"],
            help="Choose the AI method for query matching"
        )
        st.session_state.method = method
        
        st.markdown("---")
        
        # Statistics
        st.header("📊 Statistics")
        df = chatbot_system['dataframe']
        st.metric("Total Questions", len(df))
        st.metric("Categories", df['Category'].nunique())
        
        # Show categories
        st.markdown("**Available Categories:**")
        categories = df['Category'].unique()
        for cat in categories:
            count = len(df[df['Category'] == cat])
            st.write(f"• {cat.replace('_', ' ').title()}: {count} questions")
        
        st.markdown("---")
        
        # Quick queries
        st.header("💡 Quick Queries")
        quick_queries = [
            "Check my balance",
            "How to transfer money?",
            "Apply for loan",
            "Credit card benefits",
            "Nearest ATM",
            "Open new account",
            "Customer care number",
            "Interest rates"
        ]
        
        for query in quick_queries:
            if st.button(query, key=f"quick_{query}", use_container_width=True):
                st.session_state.user_input = query
                st.rerun()
        
        st.markdown("---")
        
        # Clear chat
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.session_state.messages.append({
                'role': 'bot',
                'content': "Chat cleared! How can I help you?",
                'category': 'system',
                'similarity': 1.0
            })
            st.rerun()
        
        st.markdown("---")
        
        # About
        st.header("ℹ️ About")
        st.info(
            "This chatbot uses advanced NLP techniques:\n\n"
            "**TF-IDF**: Traditional text vectorization\n\n"
            "**Sentence Transformers**: Deep learning-based semantic matching\n\n"
            "Built with Streamlit, NLTK, and Scikit-learn"
        )
        
        st.markdown("---")
        st.markdown("**Developed for NLP Assignment**")
        st.markdown("**Model**: all-MiniLM-L6-v2")
    
    # Main chat area
    chat_container = st.container()
    
    with chat_container:
        # Display chat messages
        for message in st.session_state.messages:
            if message['role'] == 'user':
                st.markdown(
                    f'<div class="chat-message user-message" style="color: #1a1a1a !important;">'
                    f'<strong style="color: #1565c0;">🧑 You:</strong><br>'
                    f'<span style="color: #1a1a1a;">{message["content"]}</span>'
                    f'</div>',
                    unsafe_allow_html=True
                )
            else:
                # Show category and similarity for bot responses (except welcome)
                similarity_text = ""
                if message.get('category') not in ['welcome', 'system']:
                    similarity_text = f'<small style="color: #424242;"><i>Category: {message.get("category", "N/A").replace("_", " ").title()} | Confidence: {message.get("similarity", 0):.2%}</i></small><br><br>'
                
                st.markdown(
                    f'<div class="chat-message bot-message" style="color: #1a1a1a !important;">'
                    f'<strong style="color: #2e7d32;">🤖 Bank Bot:</strong><br>{similarity_text}'
                    f'<span style="color: #1a1a1a; white-space: pre-wrap;">{message["content"]}</span>'
                    f'</div>',
                    unsafe_allow_html=True
                )
    
    # Input area
    st.markdown("---")
    col1, col2 = st.columns([5, 1])
    
    with col1:
        user_input = st.text_input(
            "Type your question here...",
            key="user_input_field",
            placeholder="e.g., How can I check my account balance?",
            label_visibility="collapsed"
        )
    
    with col2:
        send_button = st.button("Send 📤", use_container_width=True)
    
    # Process input
    if send_button or (hasattr(st.session_state, 'user_input') and st.session_state.user_input):
        # Get user input
        if hasattr(st.session_state, 'user_input'):
            query = st.session_state.user_input
            delattr(st.session_state, 'user_input')
        else:
            query = user_input
        
        if query.strip():
            # Add user message
            st.session_state.messages.append({
                'role': 'user',
                'content': query
            })
            
            # Show typing indicator
            with st.spinner("Thinking..."):
                time.sleep(0.5)  # Simulate thinking
                
                # Get bot response based on selected method
                if st.session_state.method == 'TF-IDF':
                    response = get_response_tfidf(query, chatbot_system)
                else:
                    response = get_response_transformer(query, chatbot_system, sentence_model)
            
            # Add bot response
            st.session_state.messages.append({
                'role': 'bot',
                'content': response['answer'],
                'category': response['category'],
                'similarity': response['similarity']
            })
            
            # Rerun to update chat
            st.rerun()
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #666;'>"
        "<small>Bank Query Bot v1.0 | Powered by AI & NLP | For educational purposes</small>"
        "</div>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()