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
            'tasty', 'delicious', 'fun', 'exciting', 'cool', 'smart', 'efficient', 'reliable',
            'solid', 'premium', 'flawless', 'indestructible', 'luxurious', 'grateful', 'joy',
            'bliss', 'obsessed', 'thrilled', 'ecstatic', 'perfect', 'flawless', 'stunning'
        ])
        
        self.negative_words = set([
            'bad', 'terrible', 'awful', 'horrible', 'worst', 'hate', 'dislike', 'poor',
            'disappointing', 'disappointed', 'waste', 'useless', 'broken', 'defective',
            'slow', 'difficult', 'hard', 'complicated', 'confusing', 'rude', 'unfriendly',
            'dirty', 'messy', 'expensive', 'overpriced', 'cheap', 'flimsy', 'uncomfortable',
            'boring', 'annoying', 'frustrating', 'angry', 'upset', 'sad', 'regret', 'avoid',
            'never', 'problem', 'issue', 'error', 'fail', 'failed', 'wrong', 'trash', 'garbage',
            'junk', 'scam', 'ripoff', 'furious', 'disgusted', 'appalled', 'devastated', 'horrified'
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
# DATASET MANAGER - UPDATED WITH 120+ SAMPLES PER CLASS
# ============================================================
class DatasetManager:
    """Generate and manage demo datasets for training"""
    
    def __init__(self):
        self.sample_reviews = {
            'positive': [
                # Product Quality (20)
                "This thing is built like a tank, solid and reliable.",
                "Five stars isn't enough, deserves ten stars honestly.",
                "Still working perfectly after three years of heavy use.",
                "The craftsmanship is museum-quality, absolutely stunning.",
                "Feels premium in every detail, worth every cent.",
                "The materials are top-tier, you can feel the quality.",
                "Survived my toddler's abuse, indestructible design.",
                "The finish is flawless, zero imperfections anywhere.",
                "Heavy-duty construction that actually lasts, refreshing.",
                "The precision engineering shows in every component.",
                "Silky smooth operation, glides like butter.",
                "The texture is luxurious, better than products twice the price.",
                "Zero wobble or play, perfectly machined fit.",
                "The ceramic coating is gorgeous and scratch-proof.",
                "Reinforced joints that won't loosen over time.",
                "The carbon fiber weave is beautiful and functional.",
                "Tempered glass survived my drop test, impressive.",
                "The brass hardware patinas beautifully with age.",
                "Stitching is uniform and tight, artisan quality.",
                "The waterproofing actually works, tested in heavy rain.",
                
                # Service Experience (20)
                "They answered my email at 2 AM, incredible dedication.",
                "The rep remembered my name from six months ago, wow.",
                "Free upgrade to express shipping without me asking.",
                "They called to confirm I was happy before delivery.",
                "The installer stayed late to finish everything perfectly.",
                "Handwritten thank-you note in the package, personal touch.",
                "They fixed my issue in one chat message, experts.",
                "The follow-up call a week later was thoughtful.",
                "Complimentary gift wrapping that looked professional.",
                "They honored a sale price from two weeks ago, generous.",
                "The delivery guy carried it upstairs for me, kind.",
                "Real-time tracking with photo proof of delivery.",
                "They proactively warned me about a delay, transparent.",
                "The tutorial video they sent was genuinely helpful.",
                "Priority support even though I'm not a premium member.",
                "They replaced a two-year-old item under warranty, stand-up.",
                "The chat agent cracked a joke, made my day better.",
                "Same-day delivery on a Sunday, how is that possible?",
                "They donated 10% to charity on my behalf, good people.",
                "The return label was prepaid, zero hassle whatsoever.",
                
                # Value & Pricing (20)
                "The quality rivals brands that charge triple the price.",
                "Bought it on sale, would pay full price happily now.",
                "The bundle deal was genuinely amazing value.",
                "Free lifetime replacements on consumables, unheard of.",
                "The student discount was 50% off, so grateful.",
                "Refurbished unit looked brand new, saved $200.",
                "The loyalty points actually add up to real savings.",
                "No subscription traps, buy once own forever.",
                "The bulk pricing made it cheaper than DIY.",
                "Included accessories that others charge extra for.",
                "The trade-in program gave me more than expected.",
                "Price matched and beat competitor by 10%, aggressive.",
                "The financing was 0% APR, no catch at all.",
                "Free samples included that I actually wanted.",
                "The warranty extension was reasonably priced.",
                "Military discount was automatic, no verification hassle.",
                "The referral credit hit my account instantly.",
                "Price dropped after purchase, they refunded difference.",
                "The 'imperfect' sale items were flawless, steal.",
                "Subscription pause feature without penalties, fair.",
                
                # Experience & Emotion (20)
                "This made my mom cry tears of joy, perfect gift.",
                "I literally danced when I opened the box.",
                "The unboxing felt like a luxury experience.",
                "This solved a problem I had for years, relief!",
                "My productivity doubled overnight, game changer.",
                "The kids haven't stopped playing with it, worth it.",
                "I smiled for an hour after first use, pure joy.",
                "This restored my faith in online shopping.",
                "My friends are jealous, feels good honestly.",
                "The compliments I get make me feel fancy.",
                "This was the highlight of my entire month.",
                "I feel smarter just owning this, weird but true.",
                "My therapist noticed I'm less stressed, thanks to this.",
                "The nostalgia hit hard, childhood memories revived.",
                "This made me look like a hero at work.",
                "I proposed with this and she said yes, forever grateful.",
                "My dad finally approved of something I bought, miracle.",
                "This turned my apartment into a home, cozy vibes.",
                "The confidence boost from using this is real.",
                "I catch myself smiling at random, this brings joy.",
                
                # Specific Praise (20)
                "The camera captures colors accurately, photographer approved.",
                "The coffee tastes like a professional barista made it.",
                "The mattress fixed my back pain, sleeping like baby.",
                "The noise cancellation is eerie silence, magical.",
                "The battery lasts two full days, freedom!",
                "The recipe book included has become my favorite.",
                "The scent is subtle and elegant, not overpowering.",
                "The ergonomic design eliminated my wrist strain.",
                "The soundstage is wide, hearing details I missed.",
                "The temperature control is precise to the degree.",
                "The AI suggestions are actually relevant, scary smart.",
                "The safety features let me sleep peacefully at night.",
                "The customization options are endless, personal paradise.",
                "The integration with my other devices is seamless.",
                "The tutorial got me from zero to expert in hours.",
                "The community forum is active and helpful, bonus.",
                "The packaging was eco-friendly and still protective.",
                "The updates add real features, not just bug fixes.",
                "The accessibility options are thoughtful and inclusive.",
                "The documentation is written by humans, not robots.",
                
                # Short & Punchy (20)
                "Perfect.",
                "Buy immediately.",
                "Worth every penny.",
                "Life changing.",
                "Can't live without.",
                "Forever customer.",
                "Exceeded dreams.",
                "Pure bliss.",
                "Absolutely flawless.",
                "Instant favorite.",
                "Best ever.",
                "Mind blown.",
                "Obsessed.",
                "Delighted.",
                "Thrilled.",
                "Grateful.",
                "Impressed.",
                "Satisfied.",
                "Ecstatic.",
                "In love."
            ],
            'negative': [
                # Product Quality (20)
                "This thing is a piece of junk, fell apart in my hands.",
                "Zero stars if I could, total garbage quality.",
                "Fell apart after the first use, what a joke.",
                "Flimsy construction, feels like it will snap any second.",
                "The material is cheap plastic, not worth a dime.",
                "Rusted within a week, complete garbage metal.",
                "The stitching came loose after one wear, pathetic.",
                "Screen cracked on its own, defective from factory.",
                "Buttons stopped responding after three days, useless now.",
                "The battery swelled up, almost caught fire, dangerous!",
                "Leaks everywhere, made a huge mess in my kitchen.",
                "The motor burned out after ten minutes, total failure.",
                "Scratches just by looking at it, fragile garbage.",
                "The hinge broke off, now it won't close properly.",
                "Smells like toxic chemicals, gave me a headache.",
                "The coating peeled off after first wash, disgusting.",
                "Warped in the heat, completely unusable now.",
                "The threads stripped immediately, poor engineering.",
                "Glass shattered from a tiny drop, way too fragile.",
                "The rubber melted in normal room temperature, wtf.",
                
                # Service Experience (20)
                "Waited on hold for two hours, nobody ever picked up.",
                "They hung up on me mid-sentence, absolutely rude.",
                "The manager yelled at me for asking a simple question.",
                "Promised callback in 24 hours, it's been two weeks.",
                "The support agent was clueless, kept reading scripts.",
                "They lost my return package and blamed me for it.",
                "Charged my card twice and refuse to refund, thieves!",
                "Sent me to five different departments, nobody helped.",
                "The live chat bot just loops forever, no human available.",
                "They canceled my order without telling me, found out myself.",
                "Delivery guy threw the box at my door and ran off.",
                "The installer scratched my floor and refused to pay.",
                "They changed my appointment three times, wasted my whole day.",
                "The warranty claim was denied for no valid reason.",
                "They auto-renewed my subscription without permission, scam!",
                "The rep was eating while talking, so unprofessional.",
                "They sent me someone else's private data, privacy breach!",
                "The repair took six months and came back worse.",
                "They blocked my email after I complained, cowards.",
                "The refund hit my account minus 'processing fees', robbery.",
                
                # Value & Pricing (20)
                "Paid premium price for dollar store quality, ripped off.",
                "The 'sale' price was higher than normal, deceptive!",
                "Hidden subscription fees appeared after purchase, sneaky.",
                "The accessories cost more than the main product, absurd.",
                "Shipping cost more than the item itself, ridiculous.",
                "They charge extra for basic features that should be free.",
                "The 'lifetime warranty' requires yearly payments, misleading.",
                "Had to buy proprietary parts at triple the price, trap.",
                "The discount code didn't work at checkout, false promise.",
                "They billed me in a different currency without warning.",
                "The 'free trial' auto-charged before it ended, classic scam.",
                "Repair costs more than buying new, planned obsolescence.",
                "The bundle was cheaper separately, fake deal.",
                "They raised the price after I added to cart, shady.",
                "The 'refurbished' unit was clearly used and broken.",
                "Paid express shipping, arrived slower than standard.",
                "The insurance I bought doesn't cover anything, useless.",
                "They charged restocking fee for defective item, insane!",
                "The 'exclusive offer' was available everywhere cheaper.",
                "Financing fees were hidden in fine print, predatory.",
                
                # Experience & Emotion (20)
                "I'm furious, this ruined my entire weekend plans.",
                "So angry I had to walk away before I broke something.",
                "This purchase haunts me, I regret it every day.",
                "Felt humiliated when it failed during my presentation.",
                "I'm done with this brand forever, never again.",
                "This was supposed to be a gift, now I'm embarrassed.",
                "Wasted my entire Saturday trying to make this work.",
                "I'm actually depressed about how bad this turned out.",
                "My kids were crying when this broke immediately.",
                "Had to cancel our trip because this failed last minute.",
                "I'm shaking with anger writing this review right now.",
                "This made me look incompetent in front of my boss.",
                "I feel stupid for trusting the positive reviews.",
                "This ruined the surprise I planned for months.",
                "I'm stressed just thinking about dealing with returns.",
                "My trust in online shopping is shattered because of this.",
                "This was the worst birthday present I ever received.",
                "I actually cried when I saw the damage, devastating.",
                "This failure cost me a client, professional damage.",
                "I'm disgusted by how little they care about customers.",
                
                # Specific Complaints (20)
                "The color is nothing like the photos, completely different.",
                "The sizing is way off, ordered XL fits like a medium.",
                "The sound is crackling and distorted, unlistenable.",
                "The app needs 15 permissions for no reason, spyware?",
                "The remote control doesn't work from 3 feet away, useless.",
                "The 'waterproof' watch fogged up in light rain, liars.",
                "The food arrived cold and soggy, inedible garbage.",
                "The hotel room had bed bugs, nightmare experience.",
                "The flight was delayed 8 hours with no compensation.",
                "The doctor was 2 hours late and rushed me out.",
                "The course content was from 2010, totally outdated.",
                "The software is full of bugs, crashes every 10 minutes.",
                "The 'organic' label was fake, lab tested positive for pesticides.",
                "The diamond was cloudy and included, not as described.",
                "The car makes a grinding noise, mechanic says transmission dead.",
                "The coffee tastes burnt and bitter, undrinkable sludge.",
                "The perfume smells like alcohol, no scent at all.",
                "The sunscreen gave me a rash, allergic reaction.",
                "The toy has sharp edges, cut my kid's finger.",
                "The medication expired six months ago, pharmacy negligence.",
                
                # Short & Punchy (20)
                "Trash.",
                "Do not buy.",
                "Complete scam.",
                "Waste of cash.",
                "Regret everything.",
                "Never again.",
                "Total failure.",
                "Pure garbage.",
                "Absolute ripoff.",
                "Stay away.",
                "Zero quality.",
                "Epic fail.",
                "Disgusted.",
                "Horrified.",
                "Furious.",
                "Heartbroken.",
                "Devastated.",
                "Appalled.",
                "Shocked.",
                "Enraged."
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
    
    def get_social_media_samples(self):
        return [
            {"text": "Just tried the new restaurant downtown! Amazing food!", "sentiment": "positive"},
            {"text": "Another delayed flight... this airline is the worst", "sentiment": "negative"},
            {"text": "Working from home today. Pretty standard Tuesday.", "sentiment": "neutral"}
        ]


# ============================================================
# VISUALIZATION ENGINE
# ============================================================
class VisualizationEngine:
    """Generate charts and visualizations for sentiment analysis"""
    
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
        wedges, texts, autotexts = ax.pie(
            sizes, labels=labels, colors=colors, autopct='%1.1f%%',
            startangle=90, textprops={'fontsize': 12}
        )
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
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        sentiment_map = {'positive': 1, 'neutral': 0, 'negative': -1}
        values = [sentiment_map.get(s, 0) for s in sentiments]
        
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
    """Complete Sentiment Analysis Tool with all features"""
    
    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.classifier = SentimentClassifier(model_type='logistic_regression')
        self.dataset_manager = DatasetManager()
        self.visualizer = VisualizationEngine()
        self.history = []
        self.is_model_trained = False
        
    def train_model(self, model_type='logistic_regression', n_samples=150):
        """Train the sentiment model"""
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
        """Analyze a single text"""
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
        """Analyze multiple texts"""
        if not self.is_model_trained:
            self.train_model()
        return [self.analyze_single(text) for text in texts]
    
    def analyze_social_media(self, posts):
        """Analyze social media posts with special handling"""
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
        """Get summary statistics"""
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
        """Generate all visualizations"""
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
        """Export results to various formats"""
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
        """Generate actionable insights"""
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
# FLASK APP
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