import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer

class News_Filter:
    df = None
    tfidf_matrix_np = None
    rf = None
    et = None
    svc = None
    
    X_train, X_val, X_test = None, None, None
    y_train, y_val, y_test = None, None, None
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.weights = {'rf': 0.0, 'et': 0.0, 'svc': 0.0}
    
    def split_data(self, X, y):
        X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42) 
        X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
        
        self.X_train, self.y_train = X_train, y_train
        self.X_val, self.y_val = X_val, y_val
        self.X_test, self.y_test = X_test, y_test

    def tfidf_representation(self, text_column: pd.DataFrame):
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
        
        tfidf_matrix = vectorizer.fit_transform(self.df[text_column].astype(str).tolist())
        tfidf_matrix_np = tfidf_matrix.toarray()
        self.tfidf_matrix_np = tfidf_matrix_np
        self.vectorizer = vectorizer
        return tfidf_matrix_np
    
    def random_forest(self):
        model = RandomForestClassifier(
            n_estimators=50,
            max_depth=7,
            random_state=42,
            n_jobs=1
        )
        model.fit(self.X_train, self.y_train)
        
        val_preds = model.predict(self.X_val)
        val_acc = accuracy_score(self.y_val, val_preds)
        self.weights['rf'] = val_acc
        print(f"[RF] Validation Accuracy: {val_acc:.4f}")
        
        self.rf = model
        return model
    
    def extra_tree(self):
        model = ExtraTreesClassifier(
            n_estimators=50,
            max_features='sqrt',
            bootstrap=False,
            random_state=42,
            n_jobs=1
        )
        model.fit(self.X_train, self.y_train)
        
        val_preds = model.predict(self.X_val)
        val_acc = accuracy_score(self.y_val, val_preds)
        print(f"[ET] Validation Accuracy: {val_acc:.4f}")
        
        self.et = model
        return model

    def support_vector_classifier(self):
        model = SVC(kernel='linear', C=1.0, random_state=42)
        
        model.fit(self.X_train, self.y_train)
        
        val_predictions = model.predict(self.X_val)
        val_accuracy = accuracy_score(self.y_val, val_predictions)
        print(f"[SVC] Validation Accuracy: {val_accuracy:.4f}")
        
        self.svc = model
        return model
    
    def normalize_weights(self):
        total_acc = sum(self.weights.values())
        if total_acc == 0:
            return {'rf': 1/3, 'et': 1/3, 'svc': 1/3}
        return {k: v / total_acc for k, v in self.weights.items()}

    def predict_weighted_ensemble(self, X_input: np.ndarray) -> np.ndarray:
        norm_weights = self.normalize_weights()

        rf_preds = self.rf.predict(X_input)
        et_preds = self.et.predict(X_input)
        svc_preds = self.svc.predict(X_input)

        weighted_sum = (
            norm_weights['rf'] * rf_preds +
            norm_weights['et'] * et_preds +
            norm_weights['svc'] * svc_preds
        )

        final_predictions = np.where(weighted_sum >= 0.5, 1, 0)
        return final_predictions

    def evaluate_ensemble(self):
            val_predictions = self.predict_weighted_ensemble(self.X.val)
            val_accuracy = accuracy_score(self.y_val, val_predictions)
            print(f"[Ensemble] Accuracy: {val_accuracy:.4f}")


    def filter_articles_for_llm(self, texts, X_features, df=None):
        target_df = df if df is not None else self.df
        
        if len(target_df) != len(X_features):
            raise ValueError(f"Mismatch: target_df has {len(target_df)} rows, but X_features has {len(X_features)} rows.")
            
        final_preds = self.predict_weighted_ensemble(X_features)
        ingest_mask = (final_preds == 0)
        
        df_ingest = target_df[ingest_mask].copy().reset_index(drop=True)
        df_discard = target_df[~ingest_mask].copy().reset_index(drop=True)
        
        return {
            "ingest_into_llm": df_ingest['title_text'].tolist(),
            "discarded": df_discard
        }




    