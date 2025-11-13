"""
Naive Bayes Classifier Implementation for Sentiment Analysis
Implements both Multinomial and Bernoulli Naive Bayes with Laplace smoothing.
"""

import re
from collections import defaultdict
import math


class NaiveBayesClassifier:
    """
    Base class for Naive Bayes classifiers
    """

    def __init__(self):
        """
        Initialize the classifier
        """
        self.classes = []  # List of class labels
        self.class_counts = {}  # Count of samples per class
        self.class_priors = {}  # Prior probabilities P(class)
        self.vocabulary = set()  # Set of all unique words
        self.total_samples = 0  # Total number of training samples

    def preprocess(self, text):
        """
        Preprocess text: lowercase and tokenize

        Args:
            text: Input text string

        Returns:
            List of tokens (words)
        """
        # Convert to lowercase
        text = text.lower()

        # Remove punctuation and split into words
        words = re.findall(r'\b\w+\b', text)

        return words

    def train(self, X_train, y_train):
        """
        Train the classifier

        Args:
            X_train: List of training texts
            y_train: List of training labels
        """
        raise NotImplementedError("Subclasses must implement train method")

    def predict(self, X_test):
        """
        Predict labels for test data

        Args:
            X_test: List of test texts

        Returns:
            List of predicted labels
        """
        raise NotImplementedError("Subclasses must implement predict method")


class MultinomialNaiveBayes(NaiveBayesClassifier):
    """
    Multinomial Naive Bayes Classifier
    Uses word frequency counts
    """

    def __init__(self, alpha=1.0):
        """
        Initialize Multinomial Naive Bayes classifier

        Args:
            alpha: Laplace smoothing parameter (default=1.0 for add-one smoothing)
        """
        super().__init__()
        self.alpha = alpha
        self.word_counts = {}  # word_counts[class][word] = count
        self.class_word_totals = {}  # Total word count per class

    def train(self, X_train, y_train):
        """
        Train the Multinomial Naive Bayes classifier

        Args:
            X_train: List of training texts
            y_train: List of training labels
        """
        # Initialize data structures
        self.word_counts = defaultdict(lambda: defaultdict(int))
        self.class_counts = defaultdict(int)
        self.class_word_totals = defaultdict(int)
        self.vocabulary = set()

        # Count samples and words per class
        for text, label in zip(X_train, y_train):
            self.class_counts[label] += 1

            # Tokenize text
            words = self.preprocess(text)

            # Count word frequencies
            for word in words:
                self.vocabulary.add(word)
                self.word_counts[label][word] += 1
                self.class_word_totals[label] += 1

        # Store class labels
        self.classes = list(self.class_counts.keys())
        self.total_samples = len(y_train)

        # Calculate class priors P(class)
        for label in self.classes:
            self.class_priors[label] = self.class_counts[label] / self.total_samples

    def predict(self, X_test):
        """
        Predict labels for test data using Multinomial Naive Bayes

        Args:
            X_test: List of test texts

        Returns:
            List of predicted labels
        """
        predictions = []

        for text in X_test:
            # Tokenize text
            words = self.preprocess(text)

            # Calculate log probabilities for each class
            class_scores = {}

            for label in self.classes:
                # Start with log prior
                log_prob = math.log(self.class_priors[label])

                # Add log likelihood for each word
                for word in words:
                    # Apply Laplace smoothing
                    # P(word|class) = (count(word, class) + alpha) / (total_words_in_class + alpha * |V|)
                    word_count = self.word_counts[label][word]
                    total_words = self.class_word_totals[label]
                    vocab_size = len(self.vocabulary)

                    prob = (word_count + self.alpha) / (total_words + self.alpha * vocab_size)
                    log_prob += math.log(prob)

                class_scores[label] = log_prob

            # Predict the class with highest probability
            predicted_label = max(class_scores, key=class_scores.get)
            predictions.append(predicted_label)

        return predictions


class BernoulliNaiveBayes(NaiveBayesClassifier):
    """
    Bernoulli/Multivariate Naive Bayes Classifier
    Uses binary word presence (not frequency)
    """

    def __init__(self, alpha=1.0):
        """
        Initialize Bernoulli Naive Bayes classifier

        Args:
            alpha: Laplace smoothing parameter (default=1.0 for add-one smoothing)
        """
        super().__init__()
        self.alpha = alpha
        self.word_presence = {}  # word_presence[class][word] = count of documents containing word

    def train(self, X_train, y_train):
        """
        Train the Bernoulli Naive Bayes classifier

        Args:
            X_train: List of training texts
            y_train: List of training labels
        """
        # Initialize data structures
        self.word_presence = defaultdict(lambda: defaultdict(int))
        self.class_counts = defaultdict(int)
        self.vocabulary = set()

        # Count document presence per class
        for text, label in zip(X_train, y_train):
            self.class_counts[label] += 1

            # Tokenize text
            words = self.preprocess(text)

            # Get unique words in this document
            unique_words = set(words)

            # Count document presence (binary: word present or not)
            for word in unique_words:
                self.vocabulary.add(word)
                self.word_presence[label][word] += 1

        # Store class labels
        self.classes = list(self.class_counts.keys())
        self.total_samples = len(y_train)

        # Calculate class priors P(class)
        for label in self.classes:
            self.class_priors[label] = self.class_counts[label] / self.total_samples

    def predict(self, X_test):
        """
        Predict labels for test data using Bernoulli Naive Bayes

        Args:
            X_test: List of test texts

        Returns:
            List of predicted labels
        """
        predictions = []

        for text in X_test:
            # Tokenize text
            words = self.preprocess(text)
            unique_words = set(words)

            # Calculate log probabilities for each class
            class_scores = {}

            for label in self.classes:
                # Start with log prior
                log_prob = math.log(self.class_priors[label])

                # For each word in vocabulary
                for word in self.vocabulary:
                    # Apply Laplace smoothing
                    # P(word|class) = (count(docs with word in class) + alpha) / (total_docs_in_class + 2*alpha)
                    word_doc_count = self.word_presence[label][word]
                    total_docs = self.class_counts[label]

                    # Probability that word is present in a document of this class
                    prob_present = (word_doc_count + self.alpha) / (total_docs + 2 * self.alpha)

                    # Probability that word is absent
                    prob_absent = 1 - prob_present

                    # Use presence or absence based on current document
                    if word in unique_words:
                        log_prob += math.log(prob_present)
                    else:
                        log_prob += math.log(prob_absent)

                class_scores[label] = log_prob

            # Predict the class with highest probability
            predicted_label = max(class_scores, key=class_scores.get)
            predictions.append(predicted_label)

        return predictions
