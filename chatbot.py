import csv
import re
import math
from collections import Counter

# -----------------------------------------------------
# 1. DATASET LOADING
# -----------------------------------------------------
def load_dataset(filepath="full_dataset.csv"):
    questions = []
    answers = []
    try:
        with open(filepath, mode='r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if 'Question' in row and 'Answer' in row:
                    questions.append(row['Question'])
                    answers.append(row['Answer'])
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
    return questions, answers

# -----------------------------------------------------
# 2. ADVANCED NLP PREPROCESSING
# -----------------------------------------------------
STOPWORDS = {"i", "me", "my", "we", "our", "you", "your", "he", "him", "his", "she", "her",
             "it", "its", "they", "them", "their", "what", "which", "who", "whom", "this",
             "that", "these", "those", "am", "is", "are", "was", "were", "be", "been", "have",
             "has", "had", "do", "does", "did", "a", "an", "the", "and", "but", "if", "or",
             "because", "as", "until", "while", "of", "at", "by", "for", "with", "about",
             "against", "between", "into", "through", "during", "before", "after", "to", "from",
             "in", "out", "on", "off", "over", "under", "then", "once", "here", "there", "when",
             "where", "why", "how", "all", "any", "both", "each", "few", "more", "most", "other",
             "some", "such", "no", "nor", "not", "only", "own", "same", "so", "than", "too",
             "very", "can", "will", "just", "don", "should", "now"}

def simple_stemmer(word):
    if word.endswith("ies") and len(word) > 4: return word[:-3] + "y"
    elif word.endswith("es") and len(word) > 3: return word[:-2]
    elif word.endswith("s") and len(word) > 2: return word[:-1]
    elif word.endswith("ing") and len(word) > 4: return word[:-3]
    elif word.endswith("ed") and len(word) > 3: return word[:-2]
    return word

def generate_ngrams(tokens, n=2):
    """Generates contiguous n-grams to improve phrase recognition (e.g., 'machine learning')."""
    ngrams = []
    for i in range(len(tokens) - n + 1):
        ngrams.append("_".join(tokens[i:i+n]))
    return ngrams

def preprocess_text(text, use_bigrams=True):
    """Tokenize, stem, remove stopwords, and add robust bigrams."""
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    tokens = text.split()
    cleaned = [simple_stemmer(w) for w in tokens if w not in STOPWORDS]
    
    if use_bigrams and len(cleaned) > 1:
        bigrams = generate_ngrams(cleaned, n=2)
        cleaned.extend(bigrams)
        
    return cleaned

# -----------------------------------------------------
# 3. SPELL CHECKING (LEVENSHTEIN DISTANCE)
# -----------------------------------------------------
def levenshtein_distance(s1, s2):
    """Calculates edit distance between two strings purely from scratch."""
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)
    
    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
        
    return previous_row[-1]

def spell_check_query(query_tokens, global_vocab, max_distance=2):
    """Replaces unrecognized query terms with the closest known vocabulary word."""
    corrected = []
    for token in query_tokens:
        if token in global_vocab or "_" in token:
            corrected.append(token)
            continue
            
        best_match = token
        best_dist = max_distance + 1
        
        for vocab_word in global_vocab:
            if abs(len(token) - len(vocab_word)) > max_distance: continue
            dist = levenshtein_distance(token, vocab_word)
            if dist < best_dist and dist <= max_distance:
                best_dist = dist
                best_match = vocab_word
                
            if best_dist == 1: # Greedy break
                break
                
        corrected.append(best_match)
    return corrected

# -----------------------------------------------------
# 4. CUSTOM BM25 SEARCH ALGORITHM
# -----------------------------------------------------
class BM25Retriever:
    """
    Implements industry standard BM25 ranking algorithm from scratch.
    Significantly more powerful than standard TF-IDF.
    """
    def __init__(self, questions, answers, k1=1.5, b=0.75):
        self.answers = answers
        self.k1 = k1
        self.b = b
        
        self.cleaned_docs = [preprocess_text(q, use_bigrams=True) for q in questions]
        self.N = len(self.cleaned_docs)
        self.avgdl = sum(len(doc) for doc in self.cleaned_docs) / self.N
        
        # Build global vocabulary and document term frequencies
        self.global_vocab = set(word for doc in self.cleaned_docs for word in doc)
        self.doc_freqs = []
        self.idf = {}
        
        self._initialize_bm25()

    def _initialize_bm25(self):
        # Calculate Term Frequencies
        for doc in self.cleaned_docs:
            frequencies = Counter(doc)
            self.doc_freqs.append(frequencies)
            
        # Calculate BM25 IDF: log( (N - n(qi) + 0.5) / (n(qi) + 0.5) + 1 )
        for word in self.global_vocab:
            n_qi = sum(1 for doc in self.cleaned_docs if word in doc)
            self.idf[word] = math.log(((self.N - n_qi + 0.5) / (n_qi + 0.5)) + 1.0)

    def retrieve(self, query):
        raw_query_tokens = preprocess_text(query, use_bigrams=True)
        # Apply Auto-Spell Checking
        query_tokens = spell_check_query(raw_query_tokens, self.global_vocab)
        
        scores = []
        for idx, doc in enumerate(self.cleaned_docs):
            score = 0.0
            doc_len = len(doc)
            freqs = self.doc_freqs[idx]
            
            for token in query_tokens:
                if token not in self.global_vocab: continue
                
                term_freq = freqs.get(token, 0)
                # BM25 Equation Core calculation
                numerator = self.idf[token] * term_freq * (self.k1 + 1)
                denominator = term_freq + self.k1 * (1 - self.b + self.b * (doc_len / self.avgdl))
                score += (numerator / denominator)
                
            scores.append(score)
            
        best_idx = scores.index(max(scores)) if scores else -1
        best_score = max(scores) if scores else 0.0
        
        # BM25 scores aren't natively 0.0 to 1.0 bounded like Cosine Similarity, they are absolute.
        # So we use a relative threshold (e.g. 1.0 absolute)
        if best_score < 1.0:
            return "I'm sorry, I cannot find a high-confidence answer for that.", best_score
            
        return self.answers[best_idx], best_score

# -----------------------------------------------------
# 5. NER & INTENT
# -----------------------------------------------------
def detect_intent(query):
    query_lower = query.lower().strip()
    greetings = ["hi", "hello", "hey"]
    if any(query_lower == g or query_lower.startswith(g + " ") for g in greetings): return "greeting"
    exits = ["quit", "exit", "bye", "stop"]
    if any(query_lower == e or query_lower.startswith(e + " ") for e in exits): return "exit"
    return "general"

def extract_entities(text):
    entities = {}
    person_pattern = r"\b(?:Mr\.|Mrs\.|Dr\.|Ms\.)\s+[A-Z][a-z]+\b"
    date_pattern = r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"
    acronym_pattern = r"\b[A-Z]{2,}\b"
    
    entities["PERSON"] = re.findall(person_pattern, text)
    entities["DATE"] = re.findall(date_pattern, text)
    entities["ACRONYM"] = re.findall(acronym_pattern, text)
    
    return {k: v for k, v in entities.items() if v}

# -----------------------------------------------------
# 6. TERMINAL RUNNER
# -----------------------------------------------------
def start_chat():
    print("Loading BM25 Dataset Strategy...")
    questions, answers = load_dataset("full_dataset.csv")
    retriever = BM25Retriever(questions, answers)
    
    print("\n" + "="*40)
    print("🚀 Strong NLP Chatbot (BM25 Engine)")
    print("Type 'exit' to quit.")
    print("="*40 + "\n")
    
    while True:
        try:
            user_input = input("You: ")
            if not user_input.strip(): continue
                
            intent = detect_intent(user_input)
            if intent == "exit":
                print("Bot: Goodbye!")
                break
            elif intent == "greeting":
                print("Bot: Hello there! What can I help you with?")
                continue
                
            answer, score = retriever.retrieve(user_input)
            print(f"Bot: {answer} (BM25 Score: {score:.2f})")
            
        except (KeyboardInterrupt, EOFError):
            print("\nBot: Goodbye!")
            break

if __name__ == "__main__":
    start_chat()
