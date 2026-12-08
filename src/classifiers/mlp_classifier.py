import os
import re
import joblib
import numpy as np

from sklearn.feature_extraction.text import (
    TfidfVectorizer,
    CountVectorizer
)
from sklearn.neural_network import MLPClassifier

from gensim.models import Word2Vec, KeyedVectors


class MLPClassifierModel:

    def __init__(
        self,
        embedding_method="tfidf",

        # TF-IDF / CountVectorizer parameters
        max_features=100000,
        ngram_range=(1, 2),
        min_df=2,
        stop_words="english",
        sublinear_tf=True,

        # Word2Vec / GloVe parameters
        embedding_dim=100,
        window=5,
        min_count=2,
        workers=4,
        epochs=10,
        glove_path=None,

        # MLP parameters
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        alpha=0.0001,
        batch_size=256,
        learning_rate_init=0.001,
        max_iter=100,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=10
    ):

        self.embedding_method = embedding_method

        self.embedding_dim = embedding_dim
        self.window = window
        self.min_count = min_count
        self.workers = workers
        self.epochs = epochs
        self.glove_path = glove_path

        self.vectorizer = None
        self.embedding_model = None

        # ==========================================
        # 1. Initialize representation method
        # ==========================================

        if embedding_method == "tfidf":

            self.vectorizer = TfidfVectorizer(
                max_features=max_features,
                ngram_range=ngram_range,
                min_df=min_df,
                stop_words=stop_words,
                sublinear_tf=sublinear_tf
            )

        elif embedding_method == "count":

            self.vectorizer = CountVectorizer(
                max_features=max_features,
                ngram_range=ngram_range,
                min_df=min_df,
                stop_words=stop_words
            )

        elif embedding_method in ["word2vec", "glove"]:

            pass

        else:

            raise ValueError(
                "embedding_method must be one of: "
                "'tfidf', 'count', 'word2vec', 'glove'"
            )

        # ==========================================
        # 2. Initialize MLP
        # ==========================================

        self.model = MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            activation=activation,
            solver=solver,
            alpha=alpha,
            batch_size=batch_size,
            learning_rate_init=learning_rate_init,
            max_iter=max_iter,
            early_stopping=early_stopping,
            validation_fraction=validation_fraction,
            n_iter_no_change=n_iter_no_change,
            random_state=42
        )

    # ==========================================
    # Text preprocessing
    # ==========================================

    def tokenize(self, text):

        return re.findall(
            r"\b\w+\b",
            str(text).lower()
        )

    # ==========================================
    # Load GloVe embeddings
    # ==========================================

    def load_glove(self):

        if self.glove_path is None:
            raise ValueError(
                "Please provide a valid glove_path."
            )

        if not os.path.exists(self.glove_path):
            raise FileNotFoundError(
                f"GloVe file not found: {self.glove_path}"
            )

        print("Loading pretrained GloVe embeddings...")

        self.embedding_model = (
            KeyedVectors.load_word2vec_format(
                self.glove_path,
                binary=False,
                no_header=True
            )
        )

        self.embedding_dim = self.embedding_model.vector_size

        print(
            f"GloVe loaded successfully. "
            f"Embedding dimension: {self.embedding_dim}"
        )

    # ==========================================
    # Generate document embeddings
    # ==========================================

    def document_embeddings(self, texts):

        document_vectors = []

        for text in texts:

            tokens = self.tokenize(text)

            word_vectors = []

            for token in tokens:

                if token in self.embedding_model:

                    word_vectors.append(
                        self.embedding_model[token]
                    )

            # Mean pooling
            if len(word_vectors) > 0:

                document_vector = np.mean(
                    word_vectors,
                    axis=0
                )

            else:

                document_vector = np.zeros(
                    self.embedding_dim,
                    dtype=np.float32
                )

            document_vectors.append(document_vector)

        return np.asarray(
            document_vectors,
            dtype=np.float32
        )

    # ==========================================
    # Train classifier
    # ==========================================

    def train(self, X_train, y_train):

        print(
            f"\nUsing embedding method: "
            f"{self.embedding_method}"
        )

        # ------------------------------------------
        # TF-IDF / CountVectorizer
        # ------------------------------------------

        if self.embedding_method in ["tfidf", "count"]:

            X_train_vectorized = (
                self.vectorizer.fit_transform(X_train)
            )

        # ------------------------------------------
        # Word2Vec
        # ------------------------------------------

        elif self.embedding_method == "word2vec":

            print("Training Word2Vec embeddings...")

            tokenized_texts = [
                self.tokenize(text)
                for text in X_train
            ]

            word2vec_model = Word2Vec(
                sentences=tokenized_texts,
                vector_size=self.embedding_dim,
                window=self.window,
                min_count=self.min_count,
                workers=self.workers,
                epochs=self.epochs,
                seed=42
            )

            self.embedding_model = word2vec_model.wv

            print("Word2Vec training complete.")

            X_train_vectorized = self.document_embeddings(
                X_train
            )

        # ------------------------------------------
        # GloVe
        # ------------------------------------------

        elif self.embedding_method == "glove":

            self.load_glove()

            X_train_vectorized = self.document_embeddings(
                X_train
            )

        # ------------------------------------------
        # MLP
        # ------------------------------------------

        print("Training MLP classifier...")

        self.model.fit(
            X_train_vectorized,
            y_train
        )

        print("MLP training complete.")

        print(
            f"Training iterations: {self.model.n_iter_}"
        )

        print(
            f"Final training loss: {self.model.loss_:.6f}"
        )

    # ==========================================
    # Transform texts
    # ==========================================

    def transform(self, texts):

        if self.embedding_method in ["tfidf", "count"]:

            return self.vectorizer.transform(texts)

        elif self.embedding_method in ["word2vec", "glove"]:

            return self.document_embeddings(texts)

    # ==========================================
    # Prediction
    # ==========================================

    def predict(self, texts):

        X_vectorized = self.transform(texts)

        return self.model.predict(X_vectorized)

    def predict_proba(self, texts):

        X_vectorized = self.transform(texts)

        return self.model.predict_proba(X_vectorized)

    # ==========================================
    # Save model
    # ==========================================

    def save(self, directory="models"):

        os.makedirs(directory, exist_ok=True)

        filepath = os.path.join(
            directory,
            f"{self.embedding_method}_mlp.pkl"
        )

        joblib.dump(self, filepath)

        print(f"Model saved to {filepath}")

    # ==========================================
    # Load model
    # ==========================================

    def load(self, directory="models"):

        filepath = os.path.join(
            directory,
            f"{self.embedding_method}_mlp.pkl"
        )

        if not os.path.exists(filepath):
            raise FileNotFoundError(
                f"Saved model not found: {filepath}"
            )

        saved_classifier = joblib.load(filepath)

        self.__dict__.update(
            saved_classifier.__dict__
        )

        print(f"Model loaded from {filepath}")
