import firebase_admin
from firebase_admin import credentials, firestore
import numpy as np
import pandas as pd
from datetime import datetime

class FirebaseManager:
    def __init__(self, credential_path: str = "serviceAccountKey.json"):
        """
        Initializes the Firebase Firestore client for secure, real-time multi-modal dataset management.
        """
        try:
            if not firebase_admin._apps:
                cred = credentials.Certificate(credential_path)
                firebase_admin.initialize_app(cred)
            self.db = firestore.client()
            print("[Firebase] Connected successfully to Firestore database.")
        except Exception as e:
            print(f"[Firebase Warning] Initialization failed ({e}). Running in offline/mock mode.")
            self.db = None

    def store_extracted_features(self, batch_id: str, e_score: list, b_score: list, n_matrix: list):
        if self.db is None:
            return

        doc_ref = self.db.collection('sentiment_features').document(batch_id)
        payload = {
            "Escore": e_score,
            "Bscore": b_score,
            "Nmatrix": n_matrix,
            "timestamp": datetime.utcnow().isoformat()
        }
        try:
            doc_ref.set(payload, timeout=10)
            print(f"[Firebase] Stored sentiment extraction vectors for batch ID: {batch_id}")
        except Exception as e:
            print(f"[Firebase Warning] store_extracted_features failed ({e}). Continuing offline.")

    def fetch_extracted_features(self, batch_id: str) -> dict:
        if self.db is None:
            return None

        doc_ref = self.db.collection('sentiment_features').document(batch_id)
        try:
            doc = doc_ref.get(timeout=10)
        except Exception as e:
            print(f"[Firebase Warning] fetch_extracted_features failed ({e}). Treating as no cache.")
            return None
        if doc.exists:
            print(f"[Firebase] Retrieved cached sentiment vectors for batch ID: {batch_id}")
            return doc.to_dict()
        print(f"[Firebase] No cached sentiment vector found for batch ID: {batch_id}")
        return None

    def store_cached_market_features(self, dataset_name: str, df: pd.DataFrame):
        #processed pre-processing market and macro features to maintain data integrity and speed up pipelines.
        if self.db is None:
            return

        # Convert DataFrame to records dictionary for Firestore storage
        records = df.tail(100).to_dict(orient='records')  # Store last 100 historical rolling instances
        doc_ref = self.db.collection('cached_market_features').document(dataset_name)
        try:
            doc_ref.set({
                "records": records,
                "updated_at": datetime.utcnow().isoformat()
            }, timeout=10)
            print(f"[Firebase] Successfully cached {len(records)} records for dataset: {dataset_name}")
        except Exception as e:
            print(f"[Firebase Warning] store_cached_market_features failed ({e}). Continuing offline.")

    def fetch_cached_market_features(self, dataset_name: str) -> pd.DataFrame:
        if self.db is None:
            return None

        doc_ref = self.db.collection('cached_market_features').document(dataset_name)
        try:
            doc = doc_ref.get(timeout=10)
        except Exception as e:
            print(f"[Firebase Warning] fetch_cached_market_features failed ({e}). Treating as no cache.")
            return None
        if doc.exists:
            data = doc.to_dict()
            df = pd.DataFrame(data.get("records", []))
            print(f"[Firebase] Loaded cached market dataset '{dataset_name}' with shape {df.shape}")
            return df
        print(f"[Firebase] No cache found for dataset: {dataset_name}")
        return None

    