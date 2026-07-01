import math
import re
from collections import defaultdict

class NaiveBayesClassifier:
    def __init__(self, alpha=1.0):
        """
        Initialize the Naive Bayes Spam Classifier.
        alpha: float, Laplace smoothing parameter (default 1.0)
        """
        self.alpha = alpha
        self.class_counts = defaultdict(int)  # number of documents in each class ('spam', 'ham')
        self.word_counts = {
            'spam': defaultdict(int),
            'ham': defaultdict(int)
        }  # occurrence of each word in each class
        self.total_words = {'spam': 0, 'ham': 0}  # total count of words in each class
        self.vocab = set()  # set of unique words observed in training
        self.num_docs = 0  # total number of documents
        self.raw_documents = []  # keep raw documents for inspection/stats

    def tokenize(self, text):
        """
        Converts text to lowercase and extracts alpha-numeric word tokens.
        """
        if not text:
            return []
        return re.findall(r'\b[a-z0-9]+\b', text.lower())

    def train(self, dataset):
        """
        Trains the classifier on a list of documents.
        dataset: list of dicts, each with 'text' and 'category' (spam/ham)
        """
        for item in dataset:
            text = item.get('text', '')
            category = item.get('category') or item.get('label')
            if not text or not category:
                continue
            self.train_single(text, category)

    def train_single(self, text, category):
        """
        Train the classifier on a single new document (incremental training).
        """
        category = category.lower()
        if category not in ['spam', 'ham']:
            return
            
        self.class_counts[category] += 1
        self.num_docs += 1
        self.raw_documents.append({'text': text, 'category': category})
        
        words = self.tokenize(text)
        for word in words:
            self.word_counts[category][word] += 1
            self.total_words[category] += 1
            self.vocab.add(word)

    def predict(self, text):
        """
        Predicts if a text is spam or ham.
        Returns a dict with:
        - label: 'spam' or 'ham'
        - spam_probability: float [0, 1]
        - word_details: list of dicts showing calculations for words that matched the vocabulary
        """
        words = self.tokenize(text)
        
        # If classifier is not trained or text has no words
        if self.num_docs == 0 or not self.vocab:
            return {
                'label': 'ham',
                'spam_probability': 0.5,
                'word_details': []
            }
            
        # Count of spam/ham docs
        spam_docs = self.class_counts['spam']
        ham_docs = self.class_counts['ham']
        
        # Avoid division by zero if dataset is completely skewed
        prob_spam_prior = spam_docs / self.num_docs if self.num_docs > 0 else 0.5
        prob_ham_prior = ham_docs / self.num_docs if self.num_docs > 0 else 0.5
        
        # Use log priors to avoid underflow
        log_prior_spam = math.log(prob_spam_prior if prob_spam_prior > 0 else 1e-10)
        log_prior_ham = math.log(prob_ham_prior if prob_ham_prior > 0 else 1e-10)
        
        log_prob_spam = log_prior_spam
        log_prob_ham = log_prior_ham
        
        word_details = []
        vocab_size = len(self.vocab)
        
        # Compute denominator for likelihood with Laplace smoothing
        # P(word | class) = (word_count_in_class + alpha) / (total_words_in_class + alpha * vocab_size)
        denom_spam = self.total_words['spam'] + (self.alpha * vocab_size)
        denom_ham = self.total_words['ham'] + (self.alpha * vocab_size)
        
        matched_words = set()
        for word in words:
            # We only evaluate words in our vocabulary
            if word not in self.vocab:
                continue
                
            count_spam = self.word_counts['spam'][word]
            count_ham = self.word_counts['ham'][word]
            
            prob_word_given_spam = (count_spam + self.alpha) / denom_spam
            prob_word_given_ham = (count_ham + self.alpha) / denom_ham
            
            log_prob_spam += math.log(prob_word_given_spam)
            log_prob_ham += math.log(prob_word_given_ham)
            
            # Avoid repeating word logs in details
            if word not in matched_words:
                matched_words.add(word)
                word_details.append({
                    'word': word,
                    'spam_count': count_spam,
                    'ham_count': count_ham,
                    'spam_prob': prob_word_given_spam,
                    'ham_prob': prob_word_given_ham,
                    # Ratio of P(word | spam) / P(word | ham).
                    # Higher = word is stronger indicator of spam.
                    'ratio': prob_word_given_spam / prob_word_given_ham if prob_word_given_ham > 0 else 1000.0
                })
                
        # Calculate P(Spam | text) from log probabilities:
        # P(Spam | text) = P(text | Spam)*P(Spam) / [ P(text | Spam)*P(Spam) + P(text | Ham)*P(Ham) ]
        # P(Spam | text) = exp(log_prob_spam) / (exp(log_prob_spam) + exp(log_prob_ham))
        # Divide numerator and denominator by exp(log_prob_spam):
        # P(Spam | text) = 1 / (1 + exp(log_prob_ham - log_prob_spam))
        try:
            diff = log_prob_ham - log_prob_spam
            # Cap difference to prevent overflow in math.exp
            diff = max(-100.0, min(100.0, diff))
            spam_probability = 1.0 / (1.0 + math.exp(diff))
        except ZeroDivisionError:
            spam_probability = 0.5
            
        return {
            'label': 'spam' if spam_probability >= 0.5 else 'ham',
            'spam_probability': spam_probability,
            'word_details': sorted(word_details, key=lambda x: abs(math.log(x['ratio'])), reverse=True)
        }

    def get_stats(self):
        """
        Returns model statistics for the UI.
        """
        vocab_size = len(self.vocab)
        spam_docs = self.class_counts['spam']
        ham_docs = self.class_counts['ham']
        
        # Calculate top words for spam and ham
        # Sort words in vocabulary by ratio of likelihoods
        top_spam_words = []
        top_ham_words = []
        
        denom_spam = self.total_words['spam'] + (self.alpha * vocab_size) if vocab_size > 0 else 1
        denom_ham = self.total_words['ham'] + (self.alpha * vocab_size) if vocab_size > 0 else 1
        
        word_ratios = []
        for word in self.vocab:
            # We want words that appear at least once to be meaningful
            count_spam = self.word_counts['spam'][word]
            count_ham = self.word_counts['ham'][word]
            
            p_spam = (count_spam + self.alpha) / denom_spam
            p_ham = (count_ham + self.alpha) / denom_ham
            
            ratio = p_spam / p_ham
            word_ratios.append((word, ratio, count_spam, count_ham))
            
        # Top spam indicators (ratio > 1, sorted descending)
        spam_sorted = sorted([w for w in word_ratios if w[2] > 0], key=lambda x: x[1], reverse=True)
        # Top ham indicators (ratio < 1, sorted ascending)
        ham_sorted = sorted([w for w in word_ratios if w[3] > 0], key=lambda x: x[1])
        
        for w, r, cs, ch in spam_sorted[:15]:
            top_spam_words.append({'word': w, 'ratio': r, 'spam_count': cs, 'ham_count': ch})
            
        for w, r, cs, ch in ham_sorted[:15]:
            top_ham_words.append({'word': w, 'ratio': 1.0 / r if r > 0 else 1000.0, 'spam_count': cs, 'ham_count': ch})
            
        return {
            'vocab_size': vocab_size,
            'total_docs': self.num_docs,
            'spam_docs': spam_docs,
            'ham_docs': ham_docs,
            'total_words_spam': self.total_words['spam'],
            'total_words_ham': self.total_words['ham'],
            'top_spam_words': top_spam_words,
            'top_ham_words': top_ham_words,
            'documents': self.raw_documents[-40:]  # send the latest 40 documents
        }
