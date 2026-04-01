# Strong NLP Chatbot

An advanced, entirely from-scratch NLP Chatbot built in Python. This project demonstrates high-level NLP mathematical concepts without relying on heavy machine learning libraries like `scikit-learn`, `PyTorch` or `NLTK`.

## Features
- **Custom BM25 Search Algorithm**: Replaced standard TF-IDF with the industry-standard Best Matching 25 algorithm implemented natively in Python.
- **Levenshtein Distance Spell-Checking**: Auto-corrects misspelled user queries dynamically based on the dataset vocabulary.
- **N-Grams Support**: Extracts and matches bi-grams internally for phrase recognition.
- **Streamlit Web UI**: A beautiful web interface for interacting with the BM25 model.
- **NER & Intent Detection**: Custom regex-based extraction tools to detect Persons, Dates, and conversational Intents.

## Installation & Setup
1. Clone the repository to your local machine.
2. Install the lightweight UI dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the Streamlit Web Application:
   ```bash
   streamlit run app.py
   ```
4. Or, start the Terminal CLI Chat natively:
   ```bash
   python3 chatbot.py
   ```

## Customizing Data
You can easily add new knowledge to the bot by editing `full_dataset.csv`. The custom BM25 vectorizer automatically recalculates weights, Inverse Document Frequencies, and the spelling vocabulary at initialization.
