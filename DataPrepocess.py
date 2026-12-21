from DataRetrieval import Dataset
import pandas as pd
import contractions
import emoji
import re
import string
import numpy as np
from spellchecker import SpellChecker
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import nltk
from nltk.tokenize import word_tokenize
from sklearn.preprocessing import RobustScaler
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')
nltk.download('averaged_perceptron_tagger_eng')

class DataPreprocess:
    def compute_derived_features(self, df: pd.DataFrame):
        #spy_dist_sma50/ spy_dist_sma200
        sma50 = df["spy_close"].rolling(window=50).mean()  
        sma200 = df["spy_close"].rolling(window=200).mean()  
        a = df["spy_close"].mean()  
        df['spy_dist_sma50'] = (df["spy_close"] - sma50)/sma50
        df['spy_dist_sma200'] = (df["spy_close"]- sma200)/sma200

        #spy_rsi_14
        delta = df["spy_close"] - df["spy_close"].shift(1)
        gain = delta.where(delta > 0, 0.0)
        loss = -delta.where(delta < 0, 0.0)
        avg_gain = gain.rolling(window=14).mean()
        avg_loss = loss.rolling(window=14).mean()
        rs = avg_gain / avg_loss
        df['spy_rsi_14'] = 100 - (100 / (1 + rs))

        #spy_vol_ratio_20d
        vol_sma_20 = df["spy_volume"].rolling(window=20).mean() 
        df['spy_vol_ratio_20d'] = df["spy_volume"]/vol_sma_20

        #spy_return_next1d (Target Variable)
        cp_t = df["spy_close"].shift(-1)
        df['spy_return_next1d'] = ((cp_t - df['spy_close'])/df['spy_close']) * 100

        X = df.drop(columns=['spy_return_next1d'])
        y = df['spy_return_next1d']

        dt = Dataset(df=df, X=X, y=y)
        return dt
    
    def nlp_processing(self, df: pd.DataFrame, column: str) -> pd.DataFrame:
        df = df.copy()

        stop_words = set(stopwords.words('english'))
        lemmatizer = WordNetLemmatizer()
        spell = SpellChecker()

        #Pre-compile regex for efficiency
        html_pattern = re.compile(r'<[^>]+>')
        url_pattern = re.compile(r'http\S+|www\S+')
        non_word_pattern = re.compile(r'\W+')
        digits_pattern = re.compile(r'\d+')
        space_pattern = re.compile(r'\s+')
        punct_table = str.maketrans('', '', string.punctuation)

        def clean_text_fast(text: str) -> str:
            text = str(text)
            text = contractions.fix(text)
            text = emoji.demojize(text)
            text = text.lower()
            
            text = html_pattern.sub('', text)
            text = url_pattern.sub('', text)
            text = digits_pattern.sub('', text)
            text = text.translate(punct_table)
            text = non_word_pattern.sub(' ', text)
            return space_pattern.sub(' ', text).strip()
    
        cleaned_texts = df[column].apply(clean_text_fast)
        tokenized_docs = cleaned_texts.apply(word_tokenize)

        #get unique words from dataset
        unique_words = set(word for doc in tokenized_docs for word in doc if word not in stop_words)
        
        #only get unknown mispell words
        unknown_words = spell.unknown(unique_words)
            
        spell_cache = {}
        
        for word in unique_words:
            if word in unknown_words:
                corrected = spell.correction(word)
                spell_cache[word] = corrected if corrected else word
            else:
                spell_cache[word] = word

        def process_tokens(doc):
            filtered_tokens = [
                spell_cache[word] for word in doc 
                if word not in stop_words and len(word) > 1
            ]
            lemmatized = [lemmatizer.lemmatize(word) for word in filtered_tokens]
            return lemmatized

        df[column] = tokenized_docs.apply(process_tokens)

        print(df)
        return df

    '''
    def nlp_processing(df: pd.DataFrame, column: str):
        df = df.copy()
        
        #expand contractions on the selected text column
        df[column] = [contractions.fix(doc) for doc in df[column]]
        #convert emojis to text representation
        df[column] = [emoji.demojize(doc) for doc in df[column]]
    
        def clean_text(text):
            text = text.lower()
            text = BeautifulSoup(text, "html.parser").get_text()
            text = re.sub(r'http\S+|www\S+', '', text)
            text = re.sub(r'\d+', '', text)
            text = text.translate(str.maketrans('', '', string.punctuation))
            text = re.sub(r'\W+', ' ', text)
            text = re.sub(r'\s+', ' ', text).strip()
            return text
    
        #HTML tags, URLs, punctuation, and special characters are removed 
        df[column] = [clean_text(doc) for doc in df[column]]
        
        #Tokenized text into individual words
        df[column] = [word_tokenize(doc) for doc in df[column]]

        #checked and correct misspelled words
        spell = SpellChecker()
        df[column] = [[spell.correction(word) for word in doc] for doc in df[column]]
        #common stopwords are removed
        stop_words = set(stopwords.words('english'))
        df[column] = [[word for word in doc if word not in stop_words] for doc in df[column]]
        #converting remaining words to its base dictionary form
        lemmatizer = WordNetLemmatizer()
        df[column] = [[lemmatizer.lemmatize(word) for word in doc] for doc in  df[column]]
        #Part-of-Speech (POS) tagging 
        df[column] = [nltk.pos_tag(doc) for doc in df[column]]
        
        return df 
        '''

    def scaling(self, df: pd.DataFrame):
        df = df.copy()
        df["spy_close_log"] = np.log(df["spy_close"] / df["spy_close"].shift(1))
        df["spy_open_log"] = np.log(df["spy_open"] / df["spy_close"].shift(1))
        df["spy_volume_log"] = np.log1p(df["spy_volume"])
    
        cols_to_scale = [
            "spy_open", "spy_high", "spy_low", "spy_close", "spy_volume",
            "spy_return_1d", "spy_gap_pct", "spy_range_pct", "spy_return_5d", "spy_return_20d",
            "vix_close", "vix_pct_chg",
            "gs10", "gs2", "gs3m", "gs1", "gs5", "gs30", "t10y2y", "t10y3m",
            "unemployment_rate", "initial_claims", "unemp_3m_avg", "claims_yoy_pct",
            "cpi_all_items", "core_cpi", "core_pce", "cpi_yoy_pct", "core_cpi_yoy_pct", "core_pce_yoy_pct",
            "spy_dist_sma50", "spy_dist_sma200", "spy_rsi_14", "spy_vol_ratio_20d","spy_close_log", "spy_open_log", "spy_volume_log"
        ]
        
        # Filter list to only columns currently existing in the dataframe
        cols_to_scale = [col for col in cols_to_scale if col in df.columns]
        scaler = RobustScaler()
        df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])
        return df
    
    def forward_uphill_sampling(self, macro_df: pd.DataFrame, market_df: pd.DataFrame, yield_df: pd.DataFrame, date: str):
        macro_df = macro_df.copy()
        market_df = market_df.copy()
        yield__df = yield_df.copy()

        macro_df[date] = pd.to_datetime(macro_df[date])
        yield_df[date] = pd.to_datetime(yield_df[date])
        market_df[date] = pd.to_datetime(market_df[date])
        macro_df.set_index(date, inplace=True)
        yield_df.set_index(date, inplace=True)
        market_df.set_index(date, inplace=True)

        df = market_df.join(macro_df, how="left")
        df = df.join(yield_df, how="left")

        #Forward-fill upsampling 
        df = df.ffill()
        return df

    