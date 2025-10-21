
# Bank Query Chatbot

This project implements a simple bank query chatbot using two NLP approaches: TF-IDF and Sentence Transformers. The chatbot is designed to answer common banking-related questions based on a predefined knowledge base.

## Project Structure

*   `app.py`: The main Streamlit application file.
*   `cleaned_bank_faq.csv`: The dataset containing bank questions and answers.
*   `chatbot_system.pkl`: A pickle file containing the trained TF-IDF vectorizer, TF-IDF matrix, Sentence Transformer model name, question embeddings, and the preprocessing function.
*   `model_info.pkl`: A pickle file containing information about the trained models.
*   `question_embeddings.npy`: A NumPy file containing the sentence embeddings for the questions.
*   `tfidf_vectorizer.pkl`: A pickle file containing the trained TF-IDF vectorizer.
*   `requirements.txt`: A file listing the necessary Python libraries and their versions.

## Setup and Deployment

1.  **Download Files:** Download all the files listed above from the Colab notebook.
2.  **Create GitHub Repository:** Create a new public or private repository on GitHub.
3.  **Upload Files:** Upload all the downloaded files to your new GitHub repository.
4.  **Deploy to Streamlit:**
    *   Go to [Streamlit Cloud](https://share.streamlit.io/).
    *   Click "New app".
    *   Connect your GitHub account and select the repository you just created.
    *   Specify `app.py` as the main file path.
    *   Click "Deploy!". Streamlit will automatically install the dependencies from `requirements.txt` and launch your chatbot app.

## How to Use

Once the Streamlit app is deployed, you can interact with the bank query chatbot by typing your questions into the text input field and pressing "Send". You can also select between the TF-IDF and Sentence Transformer methods in the sidebar.

## Technologies Used

*   Python
*   Streamlit
*   NLTK (for text preprocessing)
*   Scikit-learn (for TF-IDF and cosine similarity)
*   Sentence Transformers (for generating embeddings)
*   Pandas (for data handling)
*   NumPy (for numerical operations)
