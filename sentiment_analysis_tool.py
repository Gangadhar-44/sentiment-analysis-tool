"""
Sentiment Analysis Tool - Complete Python Module
=================================================
A comprehensive sentiment analysis application using NLP techniques.
Analyzes customer reviews and social media comments to determine sentiment
polarity (positive, negative, neutral) with rich visualization capabilities.

Technologies: Python, Scikit-learn, NLTK, Flask, HTML/CSS
"""

import os
import json
import pickle
import base64
import re
import string
from io import BytesIO
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# ============================================================
# TEXT PREPROCESSOR
# ============================================================
class TextPreprocessor:
    """Advanced text preprocessing for sentiment analysis"""

    def __init__(self):
        self.stopwords = set([
            'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', 'your', 'yours',
            'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', 'her', 'hers',
            'herself', 'it', 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves',
            'what', 'which', 'who', 'whom', 'this', 'that', 'these', 'those', 'am', 'is', 'are',
            'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having', 'do', 'does',
            'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until',
            'while', 'of', 'at', 'by', 'for', 'with', 'through', 'during', 'before', 'after',
            'above', 'below', 'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again',
            'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why', 'how', 'all',
            'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor',
            'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will',
            'just', 'don', 'should', 'now', 'd', 'll', 'm', 'o', 're', 've', 'y', 'ain', 'aren',
            'couldn', 'didn', 'doesn', 'hadn', 'hasn', 'haven', 'isn', 'ma', 'mightn', 'mustn',
            'needn', 'shan', 'shouldn', 'wasn', 'weren', 'won', 'wouldn'
        ])

        self.positive_words = set([
            'good', 'great', 'excellent', 'amazing', 'awesome', 'fantastic', 'wonderful', 
            'love', 'like', 'best', 'perfect', 'happy', 'satisfied', 'recommend', 'impressive',
            'outstanding', 'brilliant', 'superb', 'delightful', 'pleased', 'enjoy', 'nice',
            'beautiful', 'clean', 'friendly', 'helpful', 'professional', 'fast', 'easy',
            'smooth', 'comfortable', 'quality', 'value', 'worth', 'affordable', 'fresh',
            'tasty', 'delicious', 'fun', 'exciting', 'cool', 'smart', 'efficient', 'reliable'
        ])

        self.negative_words = set([
            'bad', 'terrible', 'awful', 'horrible', 'worst', 'hate', 'dislike', 'poor',
            'disappointing', 'disappointed', 'waste', 'useless', 'broken', 'defective',
            'slow', 'difficult', 'hard', 'complicated', 'confusing', 'rude', 'unfriendly',
            'dirty', 'messy', 'expensive', 'overpriced', 'cheap', 'flimsy', 'uncomfortable',
            'boring', 'annoying', 'frustrating', 'angry', 'upset', 'sad', 'regret', 'avoid',
            'never', 'worst', 'problem', 'issue', 'error', 'fail', 'failed', 'wrong'
        ])

        self.intensifiers = {
            'very': 1.5, 'extremely': 2.0, 'really': 1.5, 'quite': 1.3, 'pretty': 1.2,
            'so': 1.5, 'too': 1.4, 'incredibly': 2.0, 'absolutely': 2.0, 'totally': 1.8,
            'completely': 1.8, 'utterly': 2.0, 'highly': 1.7, 'exceptionally': 2.0
        }

        self.negations = set(['not', 'no', 'never', 'none', 'nobody', 'nothing', 'neither', 'nowhere', 'hardly', 'scarcely', 'barely', 'dont', 'doesnt', 'didnt', 'wasnt', 'werent', 'hasnt', 'havent', 'hadnt', 'cant', 'couldnt', 'wont', 'wouldnt', 'shouldnt', 'isnt', 'arent', 'aint'])

    def clean_text(self, text):
        if not isinstance(text, str):
            text = str(text)
        text = text.lower()
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        text = re.sub(r'\S+@\S+', '', text)
        text = re.sub(r'[@#]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        text = re.sub(r'[^a-zA-Z\s!?.,]', '', text)
        return text

    def tokenize(self, text):
        return text.split()

    def remove_stopwords(self, tokens):
        return [token for token in tokens if token not in self.stopwords and len(token) > 2]

    def preprocess(self, text, remove_stops=True):
        text = self.clean_text(text)
        tokens = self.tokenize(text)
        if remove_stops:
            tokens = self.remove_stopwords(tokens)
        return ' '.join(tokens)

    def get_sentiment_lexicon_score(self, text):
        tokens = self.clean_text(text).split()
        score = 0
        negation_active = False

        for i, token in enumerate(tokens):
            if token in self.negations:
                negation_active = True
                continue

            intensifier = 1.0
            if i > 0 and tokens[i-1] in self.intensifiers:
                intensifier = self.intensifiers[tokens[i-1]]

            word_score = 0
            if token in self.positive_words:
                word_score = 1 * intensifier
            elif token in self.negative_words:
                word_score = -1 * intensifier

            if negation_active:
                word_score *= -0.5
                negation_active = False

            score += word_score

        return score


# ============================================================
# SENTIMENT CLASSIFIER
# ============================================================
class SentimentClassifier:
    """ML-based sentiment classifier with multiple algorithms"""

    def __init__(self, model_type='naive_bayes'):
        self.model_type = model_type
        self.vectorizer = TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95
        )
        self.model = None
        self.is_trained = False
        self.preprocessor = TextPreprocessor()

        if model_type == 'naive_bayes':
            self.model = MultinomialNB()
        elif model_type == 'logistic_regression':
            self.model = LogisticRegression(max_iter=1000, C=1.0)
        elif model_type == 'random_forest':
            self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        else:
            self.model = MultinomialNB()

    def train(self, texts, labels):
        processed_texts = [self.preprocessor.preprocess(text) for text in texts]
        X = self.vectorizer.fit_transform(processed_texts)
        self.model.fit(X, labels)
        self.is_trained = True
        predictions = self.model.predict(X)
        return accuracy_score(labels, predictions)

    def predict(self, text):
        if not self.is_trained:
            return {'sentiment': 'neutral', 'confidence': 0.0, 'scores': {}}

        processed = self.preprocessor.preprocess(text)
        X = self.vectorizer.transform([processed])
        prediction = self.model.predict(X)[0]

        if hasattr(self.model, 'predict_proba'):
            probs = self.model.predict_proba(X)[0]
            classes = self.model.classes_
            confidence = max(probs)
            scores = {cls: round(float(prob), 4) for cls, prob in zip(classes, probs)}
        else:
            confidence = 1.0
            scores = {prediction: 1.0}

        return {
            'sentiment': prediction,
            'confidence': round(float(confidence), 4),
            'scores': scores
        }

    def predict_batch(self, texts):
        return [self.predict(text) for text in texts]

    def evaluate(self, texts, labels):
        processed_texts = [self.preprocessor.preprocess(text) for text in texts]
        X = self.vectorizer.transform(processed_texts)
        predictions = self.model.predict(X)

        accuracy = accuracy_score(labels, predictions)
        report = classification_report(labels, predictions, output_dict=True)
        cm = confusion_matrix(labels, predictions)

        return {
            'accuracy': round(accuracy, 4),
            'classification_report': report,
            'confusion_matrix': cm.tolist()
        }

    def save_model(self, filepath):
        model_data = {
            'vectorizer': self.vectorizer,
            'model': self.model,
            'model_type': self.model_type,
            'is_trained': self.is_trained
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)

    def load_model(self, filepath):
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        self.vectorizer = model_data['vectorizer']
        self.model = model_data['model']
        self.model_type = model_data['model_type']
        self.is_trained = model_data['is_trained']


# ============================================================
# DATASET MANAGER
# ============================================================
class DatasetManager:
    def __init__(self):
        self.sample_reviews = {
            'positive': [
                "This product is absolutely amazing! I love it so much.",
                "Great quality and fast delivery. Highly recommend!",
                "Best purchase I've ever made. Worth every penny.",
                "Fantastic customer service and excellent product quality.",
                "Love the design and functionality. Perfect for my needs.",
                "Outstanding experience from start to finish. Thank you!",
                "Superb quality, exceeded my expectations completely.",
                "Incredible value for money. Will definitely buy again.",
                "The team was so helpful and professional. Great job!",
                "Beautiful packaging and the product works perfectly.",
                "I'm so happy with this purchase. Five stars!",
                "Amazing features and very user-friendly interface.",
                "Top-notch quality, I couldn't be more satisfied.",
                "Excellent performance, runs smoothly without any issues.",
                "Wonderful experience, the staff was incredibly friendly.",
                "Perfect gift for my family, they all loved it!",
                "Brilliant design, very intuitive and easy to use.",
                "Fast shipping and the item arrived in perfect condition.",
                "Love love love this! Best decision ever.",
                "Exceptional quality, you can tell it's well-made.",
                "Great value, much better than competitors.",
                "So impressed with the attention to detail.",
                "Reliable and efficient, exactly what I needed.",
                "The colors are beautiful and vibrant in person.",
                "Smooth transaction, will shop here again for sure.",
                "This exceeded all my expectations, truly remarkable.",
                "Very comfortable and stylish, my new favorite!",
                "Clean, modern design that fits perfectly in my home.",
                "Helpful instructions made setup a breeze.",
                "Friendly support team resolved my issue quickly."
            ],
            'negative': [
                "Terrible product, complete waste of money.",
                "Worst experience ever. Never buying again.",
                "Poor quality and broke after one day. Very disappointed.",
                "Horrible customer service, rude and unhelpful staff.",
                "Defective item received. Refund process is a nightmare.",
                "Awful quality, nothing like the description.",
                "Hate this product. Doesn't work as advertised.",
                "Slow delivery and damaged packaging. Avoid at all costs.",
                "Completely useless, doesn't do what it claims.",
                "Very frustrating experience, regret this purchase.",
                "Cheap materials, fell apart within a week.",
                "Misleading product images, looks nothing like it.",
                "Waste of time and money. Do not recommend.",
                "The app crashes constantly, very annoying.",
                "Unprofessional behavior from the support team.",
                "Overpriced for what you get, total ripoff.",
                "Broken on arrival, terrible packaging job.",
                "False advertising, features don't exist.",
                "Difficult to use and confusing interface.",
                "Dirty and used item sent as 'new'. Unacceptable.",
                "Took forever to arrive and wrong item sent.",
                "The worst quality I've ever seen in a product.",
                "Customer service hung up on me twice. Rude!",
                "Doesn't fit properly, sizing is completely off.",
                "Stopped working after just two uses. Garbage.",
                "Hidden fees made it much more expensive.",
                "The color faded after first wash. Terrible.",
                "No instructions included, impossible to assemble.",
                "Scratched and dented, clearly not new.",
                "Worse than the previous version, downgraded."
            ],
            'neutral': [
                "The product is okay, nothing special but works.",
                "Average quality, meets basic expectations.",
                "It's fine for the price, does what it says.",
                "Standard features, similar to other products.",
                "Decent enough, not great but not bad either.",
                "The delivery was on time, product as described.",
                "It works as expected, no complaints.",
                "Reasonable quality for what you pay.",
                "Functional but lacks any standout features.",
                "Met my minimum requirements, that's about it.",
                "The item arrived in standard packaging.",
                "It's a basic model, good for beginners.",
                "Performs adequately under normal conditions.",
                "The size is standard, fits most spaces.",
                "Average customer service, got the job done.",
                "It's comparable to similar products on market.",
                "The instructions were clear and straightforward.",
                "Standard warranty terms, nothing exceptional.",
                "It does the job but doesn't impress.",
                "Middle of the road quality and pricing.",
                "The design is plain but functional.",
                "Acceptable performance for casual use.",
                "The color is exactly as shown in pictures.",
                "Shipping was standard, took about a week.",
                "It's a reliable product with no surprises.",
                "The material is common, nothing unique.",
                "Works fine but I expected a bit more.",
                "The package included all listed components.",
                "Standard features set, meets industry norms.",
                "It's practical and gets daily tasks done."
            ]
        }

    def get_training_data(self, n_samples=150):
        texts = []
        labels = []
        for sentiment, samples in self.sample_reviews.items():
            n = min(n_samples // 3, len(samples))
            selected = np.random.choice(samples, n, replace=False)
            texts.extend(selected)
            labels.extend([sentiment] * n)
        indices = np.random.permutation(len(texts))
        return [texts[i] for i in indices], [labels[i] for i in indices]

    def get_test_data(self, n_samples=30):
        return self.get_training_data(n_samples=n_samples)


# ============================================================
# VISUALIZATION ENGINE
# ============================================================
class VisualizationEngine:
    """Generate charts and visualizations"""

    def __init__(self):
        self.colors = {
            'positive': '#22c55e',
            'negative': '#ef4444',
            'neutral': '#6b7280',
            'mixed': '#f59e0b'
        }

    def create_pie_chart(self, sentiments, title="Sentiment Distribution"):
        counts = Counter(sentiments)
        labels = list(counts.keys())
        sizes = list(counts.values())
        colors = [self.colors.get(l, '#6b7280') for l in labels]

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%',
               startangle=90, textprops={'fontsize': 12})
        ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        return self._fig_to_base64(fig)

    def create_bar_chart(self, sentiments, title="Sentiment Counts"):
        counts = Counter(sentiments)
        labels = list(counts.keys())
        values = list(counts.values())
        colors = [self.colors.get(l, '#6b7280') for l in labels]

        fig, ax = plt.subplots(figsize=(8, 6))
        bars = ax.bar(labels, values, color=colors, edgecolor='white', linewidth=2)
        ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
        ax.set_ylabel('Count', fontsize=12)
        ax.set_xlabel('Sentiment', fontsize=12)
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}', ha='center', va='bottom', fontsize=11, fontweight='bold')
        plt.tight_layout()
        return self._fig_to_base64(fig)

    def create_confidence_chart(self, results, title="Confidence Distribution"):
        sentiments = [r['sentiment'] for r in results]
        confidences = [r['confidence'] for r in results]

        fig, ax = plt.subplots(figsize=(10, 6))
        for sentiment in set(sentiments):
            mask = [s == sentiment for s in sentiments]
            vals = [c for c, m in zip(confidences, mask) if m]
            ax.hist(vals, bins=10, alpha=0.7, label=sentiment, 
                   color=self.colors.get(sentiment, '#6b7280'))
        ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel('Confidence Score', fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.legend()
        plt.tight_layout()
        return self._fig_to_base64(fig)

    def create_timeline_chart(self, texts_with_timestamps, title="Sentiment Over Time"):
        sentiments = [t['sentiment'] for t in texts_with_timestamps]
        sentiment_map = {'positive': 1, 'neutral': 0, 'negative': -1}
        values = [sentiment_map.get(s, 0) for s in sentiments]

        fig, ax = plt.subplots(figsize=(12, 6))
        window = max(3, len(values) // 10)
        if len(values) >= window:
            smoothed = pd.Series(values).rolling(window=window, min_periods=1).mean()
        else:
            smoothed = values

        x = range(len(values))
        ax.plot(x, smoothed, color='#3b82f6', linewidth=2.5)
        ax.fill_between(x, smoothed, alpha=0.3, color='#3b82f6')
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel('Review Index', fontsize=12)
        ax.set_ylabel('Sentiment Score', fontsize=12)
        ax.set_ylim(-1.5, 1.5)
        plt.tight_layout()
        return self._fig_to_base64(fig)

    def create_word_frequency_chart(self, texts, sentiment, top_n=15):
        preprocessor = TextPreprocessor()
        all_words = []
        for text in texts:
            words = preprocessor.preprocess(text).split()
            all_words.extend(words)

        word_counts = Counter(all_words)
        common = word_counts.most_common(top_n)
        words = [w[0] for w in common]
        counts = [w[1] for w in common]

        fig, ax = plt.subplots(figsize=(10, 6))
        color = self.colors.get(sentiment, '#6b7280')
        bars = ax.barh(words[::-1], counts[::-1], color=color, alpha=0.8)
        ax.set_title(f'Top Words in {sentiment.capitalize()} Reviews', fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel('Frequency', fontsize=12)
        for bar in bars:
            width = bar.get_width()
            ax.text(width, bar.get_y() + bar.get_height()/2.,
                   f' {int(width)}', ha='left', va='center', fontsize=10)
        plt.tight_layout()
        return self._fig_to_base64(fig)

    def _fig_to_base64(self, fig):
        buf = BytesIO()
        fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        buf.seek(0)
        img_base64 = base64.b64encode(buf.read()).decode('utf-8')
        plt.close(fig)
        return img_base64


# ============================================================
# MAIN APPLICATION
# ============================================================
class SentimentAnalysisTool:
    """Complete Sentiment Analysis Tool"""

    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.classifier = SentimentClassifier(model_type='logistic_regression')
        self.dataset_manager = DatasetManager()
        self.visualizer = VisualizationEngine()
        self.history = []
        self.is_model_trained = False

    def train_model(self, model_type='logistic_regression', n_samples=150):
        self.classifier = SentimentClassifier(model_type=model_type)
        texts, labels = self.dataset_manager.get_training_data(n_samples=n_samples)
        accuracy = self.classifier.train(texts, labels)
        self.is_model_trained = True

        test_texts, test_labels = self.dataset_manager.get_test_data(n_samples=30)
        eval_results = self.classifier.evaluate(test_texts, test_labels)

        return {
            'model_type': model_type,
            'training_accuracy': round(accuracy, 4),
            'test_accuracy': eval_results['accuracy'],
            'classification_report': eval_results['classification_report'],
            'confusion_matrix': eval_results['confusion_matrix']
        }

    def analyze_single(self, text):
        if not self.is_model_trained:
            self.train_model()

        ml_result = self.classifier.predict(text)
        lexicon_score = self.preprocessor.get_sentiment_lexicon_score(text)

        result = {
            'text': text,
            'sentiment': ml_result['sentiment'],
            'confidence': ml_result['confidence'],
            'ml_scores': ml_result['scores'],
            'lexicon_score': round(lexicon_score, 4),
            'word_count': len(text.split()),
            'char_count': len(text),
            'timestamp': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
        }

        self.history.append(result)
        return result

    def analyze_batch(self, texts):
        if not self.is_model_trained:
            self.train_model()
        return [self.analyze_single(text) for text in texts]

    def analyze_social_media(self, posts):
        results = []
        for post in posts:
            text = post.get('text', '')
            result = self.analyze_single(text)
            result['platform'] = post.get('platform', 'unknown')
            result['hashtags'] = re.findall(r'#\w+', text)
            result['mentions'] = re.findall(r'@\w+', text)
            result['emojis'] = len(re.findall(r'[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF\U0001F1E0-\U0001F1FF]', text))
            results.append(result)
        return results

    def get_summary(self, results=None):
        if results is None:
            results = self.history
        if not results:
            return {}

        sentiments = [r['sentiment'] for r in results]
        confidences = [r['confidence'] for r in results]
        total = len(results)
        sentiment_counts = Counter(sentiments)

        return {
            'total_analyzed': total,
            'sentiment_counts': dict(sentiment_counts),
            'sentiment_percentages': {
                k: round(v/total*100, 2) for k, v in sentiment_counts.items()
            },
            'avg_confidence': round(sum(confidences)/len(confidences), 4) if confidences else 0,
            'positive_ratio': round(sentiment_counts.get('positive', 0)/total*100, 2),
            'negative_ratio': round(sentiment_counts.get('negative', 0)/total*100, 2),
            'neutral_ratio': round(sentiment_counts.get('neutral', 0)/total*100, 2)
        }

    def generate_visualizations(self, results=None):
        if results is None:
            results = self.history
        if not results:
            return {}

        sentiments = [r['sentiment'] for r in results]
        texts = [r['text'] for r in results]

        viz = {}
        viz['pie_chart'] = self.visualizer.create_pie_chart(sentiments, "Sentiment Distribution")
        viz['bar_chart'] = self.visualizer.create_bar_chart(sentiments, "Sentiment Counts")
        viz['confidence_chart'] = self.visualizer.create_confidence_chart(results, "Confidence Distribution")
        viz['timeline_chart'] = self.visualizer.create_timeline_chart(results, "Sentiment Trend")

        for sentiment in set(sentiments):
            sentiment_texts = [t for t, s in zip(texts, sentiments) if s == sentiment]
            if sentiment_texts:
                viz[f'word_freq_{sentiment}'] = self.visualizer.create_word_frequency_chart(
                    sentiment_texts, sentiment
                )

        return viz

    def export_results(self, results=None, format='json'):
        if results is None:
            results = self.history
        if format == 'json':
            return json.dumps(results, indent=2, ensure_ascii=False)
        elif format == 'csv':
            df = pd.DataFrame(results)
            return df.to_csv(index=False)
        elif format == 'summary':
            summary = self.get_summary(results)
            return json.dumps(summary, indent=2)
        else:
            return json.dumps(results, indent=2)

    def get_insights(self, results=None):
        if results is None:
            results = self.history
        summary = self.get_summary(results)
        insights = []

        pos_ratio = summary.get('positive_ratio', 0)
        neg_ratio = summary.get('negative_ratio', 0)
        neu_ratio = summary.get('neutral_ratio', 0)

        if pos_ratio > 60:
            insights.append("Overall sentiment is very positive! Customers are highly satisfied.")
        elif neg_ratio > 40:
            insights.append("High negative sentiment detected. Immediate attention needed.")
        elif neu_ratio > 50:
            insights.append("Most feedback is neutral. Opportunity to convert to positive.")

        if pos_ratio > neg_ratio:
            insights.append("Positive sentiment outweighs negative. Good brand perception.")
        else:
            insights.append("Negative sentiment is significant. Review customer experience.")

        avg_conf = summary.get('avg_confidence', 0)
        if avg_conf > 0.8:
            insights.append("High confidence scores indicate clear sentiment expressions.")
        elif avg_conf < 0.6:
            insights.append("Low confidence suggests ambiguous or mixed sentiment in reviews.")

        return insights


# ============================================================
# FLASK API (Optional - Uncomment to use)
# ============================================================
from flask import Flask, request, jsonify, render_template_string

app = Flask(__name__)
tool = SentimentAnalysisTool()

@app.route('/')
def home():
    return '''
    <!DOCTYPE html>
    <html>
    <head>
        <title>Sentiment Analysis Tool</title>
        <style>
            body { font-family: 'Segoe UI', Arial, sans-serif; max-width: 900px; margin: 40px auto; padding: 20px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); min-height: 100vh; }
            .card { background: white; padding: 35px; border-radius: 16px; box-shadow: 0 10px 40px rgba(0,0,0,0.2); margin-bottom: 25px; }
            h1 { color: #667eea; margin-bottom: 10px; }
            p { color: #666; margin-bottom: 20px; }
            textarea { width: 100%; height: 120px; padding: 15px; border: 2px solid #e2e8f0; border-radius: 10px; font-size: 16px; resize: vertical; }
            textarea:focus { outline: none; border-color: #667eea; }
            button { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; border: none; padding: 14px 40px; border-radius: 8px; font-size: 16px; cursor: pointer; margin-top: 15px; font-weight: 600; }
            button:hover { transform: translateY(-2px); box-shadow: 0 5px 20px rgba(102,126,234,0.4); }
            .result { margin-top: 20px; padding: 20px; border-radius: 10px; display: none; font-size: 16px; }
            .positive { background: #dcfce7; color: #166534; border-left: 5px solid #22c55e; }
            .negative { background: #fee2e2; color: #991b1b; border-left: 5px solid #ef4444; }
            .neutral { background: #f3f4f6; color: #374151; border-left: 5px solid #6b7280; }
            .stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px; margin-top: 20px; }
            .stat { background: white; padding: 25px; border-radius: 12px; text-align: center; border: 2px solid #e2e8f0; transition: transform 0.3s; }
            .stat:hover { transform: translateY(-5px); }
            .stat-value { font-size: 2.5rem; font-weight: bold; color: #667eea; }
            .stat-label { color: #64748b; margin-top: 5px; font-size: 14px; }
            .history { margin-top: 20px; max-height: 300px; overflow-y: auto; }
            .history-item { padding: 10px; margin-bottom: 8px; border-radius: 6px; font-size: 14px; }
            .samples { margin-top: 20px; }
            .sample-btn { background: #f1f5f9; color: #475569; border: 1px solid #cbd5e1; padding: 8px 16px; border-radius: 20px; cursor: pointer; margin: 5px; font-size: 13px; display: inline-block; }
            .sample-btn:hover { background: #e2e8f0; }
        </style>
    </head>
    <body>
        <div class="card">
            <h1>🧠 Sentiment Analysis Tool</h1>
            <p>Enter text to analyze sentiment (positive, negative, or neutral)</p>
            <textarea id="text" placeholder="Type your review, comment, or feedback here..."></textarea>
            <button onclick="analyze()">🔍 Analyze Sentiment</button>
            <div id="result" class="result"></div>
            
            <div class="samples">
                <p style="color:#64748b; font-size:13px; margin-top:20px;">Quick samples:</p>
                <span class="sample-btn" onclick="setText('This product is absolutely amazing! Best purchase ever!')">😊 Positive</span>
                <span class="sample-btn" onclick="setText('Terrible quality, broke after one day. Complete waste of money.')">😠 Negative</span>
                <span class="sample-btn" onclick="setText('The product is okay, nothing special but works fine.')">😐 Neutral</span>
                <span class="sample-btn" onclick="setText('Love the design but hate the price. Mixed feelings.')">😕 Mixed</span>
            </div>
        </div>
        
        <div class="stats">
            <div class="stat"><div class="stat-value" id="pos">0</div><div class="stat-label">Positive</div></div>
            <div class="stat"><div class="stat-value" id="neg">0</div><div class="stat-label">Negative</div></div>
            <div class="stat"><div class="stat-value" id="neu">0</div><div class="stat-label">Neutral</div></div>
        </div>
        
        <div class="card" style="display:none;" id="historyCard">
            <h3>📜 Analysis History</h3>
            <div class="history" id="history"></div>
        </div>

        <script>
            let counts = {positive: 0, negative: 0, neutral: 0};
            let history = [];
            
            function setText(text) {
                document.getElementById('text').value = text;
            }
            
            async function analyze() {
                const text = document.getElementById('text').value.trim();
                if (!text) return alert('Please enter some text!');
                
                const btn = document.querySelector('button');
                btn.textContent = 'Analyzing...';
                btn.disabled = true;
                
                try {
                    const res = await fetch('/api/analyze', {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify({text: text})
                    });
                    const data = await res.json();
                    
                    const resultDiv = document.getElementById('result');
                    resultDiv.className = 'result ' + data.sentiment;
                    resultDiv.style.display = 'block';
                    
                    const confidencePct = (data.confidence * 100).toFixed(1);
                    const emoji = data.sentiment === 'positive' ? '😊' : data.sentiment === 'negative' ? '😠' : '😐';
                    
                    resultDiv.innerHTML = `
                        <strong style="font-size:20px;">${emoji} ${data.sentiment.toUpperCase()}</strong><br>
                        <span style="opacity:0.8;">Confidence: ${confidencePct}%</span><br>
                        <span style="opacity:0.8;">Lexicon Score: ${data.lexicon_score}</span><br>
                        <span style="opacity:0.8;">Words: ${data.word_count}</span>
                    `;
                    
                    counts[data.sentiment]++;
                    document.getElementById('pos').textContent = counts.positive;
                    document.getElementById('neg').textContent = counts.negative;
                    document.getElementById('neu').textContent = counts.neutral;
                    
                    // Add to history
                    history.unshift({text: text.substring(0, 60) + '...', sentiment: data.sentiment, confidence: confidencePct});
                    updateHistory();
                    
                } catch (err) {
                    alert('Error: ' + err.message);
                }
                
                btn.textContent = '🔍 Analyze Sentiment';
                btn.disabled = false;
            }
            
            function updateHistory() {
                const histDiv = document.getElementById('history');
                const card = document.getElementById('historyCard');
                if (history.length > 0) card.style.display = 'block';
                
                histDiv.innerHTML = history.slice(0, 10).map(h => `
                    <div class="history-item ${h.sentiment}">
                        <strong>${h.sentiment.toUpperCase()}</strong> (${h.confidence}%) - ${h.text}
                    </div>
                `).join('');
            }
        </script>
    </body>
    </html>
    '''

@app.route('/api/analyze', methods=['POST'])
def analyze():
    data = request.json
    text = data.get('text', '')
    result = tool.analyze_single(text)
    return jsonify(result)

@app.route('/api/analyze-batch', methods=['POST'])
def analyze_batch():
    data = request.json
    texts = data.get('texts', [])
    results = tool.analyze_batch(texts)
    return jsonify(results)

@app.route('/api/summary')
def summary():
    return jsonify(tool.get_summary())

@app.route('/api/visualizations')
def visualizations():
    return jsonify(tool.generate_visualizations())

@app.route('/api/insights')
def insights():
    return jsonify(tool.get_insights())

if __name__ == '__main__':
    tool.train_model()
    app.run(debug=True, host='0.0.0.0', port=5000)



# ============================================================
# QUICK START
# ============================================================
if __name__ == '__main__':
    # Initialize
    tool = SentimentAnalysisTool()

    # Train
    print("Training model...")
    results = tool.train_model(model_type='logistic_regression')
    print(f"Training accuracy: {results['training_accuracy']*100:.1f}%")

    # Analyze
    result = tool.analyze_single("This product is amazing! Best purchase ever!")
    print(f"Sentiment: {result['sentiment']} (confidence: {result['confidence']})")

    # Batch
    texts = ["Great service!", "Terrible experience", "It's okay"]
    batch_results = tool.analyze_batch(texts)

    # Visualize
    viz = tool.generate_visualizations()
    print(f"Generated {len(viz)} visualizations")

    # Export
    print(tool.export_results(format='summary'))
