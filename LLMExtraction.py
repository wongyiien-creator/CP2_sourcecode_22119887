import math
import numpy as np
from typing import List, Dict, Any, Tuple
from pydantic import BaseModel
import faiss
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
import os
import getpass
import json


class VectorIndex:
    def __init__(self, dimension: int, index_type: str):
        self.dimension = dimension
        self.index = faiss.IndexFlatL2(dimension)
    def add(self, embeddings):
        self.index.add(embeddings)
    def search(self, query_vector, top_k):
        return self.index.search(query_vector, top_k)

# LLM for Semantic Extraction
class MarketContext:
    H_s: List[float] = [0.1, 0.4, 0.2, 0.8, 0.6]
    I_m: str = "Hawkish / High Volatility"
    D_a: Dict[str, str] = {"ticker": "SPY", "sector": "Broad Market"}
    T_p: str = "10 Trading Days"
    
    def to_string(self) -> str:
        return (
            f"Macro Regime: {self.I_m} | "
            f"Asset Info: {self.D_a} | "
            f"Prediction Horizon: {self.T_p} | "
            f"Recent Sentiment Trend: {self.H_s[-5:]}"
        )

class StructuredExtraction:
    Escore: List[float] = [0.0, 0.0, 0.0]  
    Bscore: List[float] = [0.0, 0.0, 0.0]  
    Nmatrix: List[List[float]] = [[0.0, 0.0], [0.0, 0.0]]  

class RetrievalEvaluation:
    confidence_score: float 
    reasoning: str
    reformulate: str
    
class Document(BaseModel):
    id: str
    content: str

class RetrievalResult(BaseModel):
    document: Document
    score: float

class LLMSemanticExtractionLayer:
    def __init__(self, threshold: float = 0.75, top_k: int = 5, encoder=None, index_type: str = "Flat", index_path: str = None):
        self.api_key = os.environ.get("GOOGLE_API_KEY")
        os.environ["GOOGLE_API_KEY"] = self.api_key
        
        if not self.api_key:
            self.api_key = getpass.getpass("Enter your Google AI API key: ")
            os.environ["GOOGLE_API_KEY"] = self.api_key

        self.llm = ChatGoogleGenerativeAI(
            model="gemini-3.6-flash", 
            google_api_key=self.api_key
        )
        
        self.embeddings_model = GoogleGenerativeAIEmbeddings(
            model="gemini-embedding-001",
            google_api_key=self.api_key
        )
        
        self.threshold = threshold
        self.top_k = top_k
        self.context = MarketContext()
        self.retrieval_evaluation = RetrievalEvaluation()
        self.structured_extraction = StructuredExtraction()
        self.encoder = encoder
        self.index_type = index_type
        self.index_path = index_path
        self.index = None
        self.documents: Dict[int, Document] = {}
        self.doc_id_to_index: Dict[str, int] = {} 
        
        # BM25 structural tracking attributes
        self.inverted_index: Dict[str, set] = {}
        self.doc_term_freqs: Dict[int, Dict[str, int]] = {}
        self.doc_lengths: Dict[int, int] = {}
        self.avg_doc_length: float = 0.0
        self.k1: float = 1.2
        self.b: float = 0.75

    def tokenize(self, text: str) -> List[str]:
        return text.lower().split()

    def index_documents(self, documents: List[Document], batch_size: int = 32):
        """Index a list of documents for both dense and sparse retrieval."""
        print(f"Indexing {len(documents)} documents...")
        total_length = 0
        for i, doc in enumerate(documents):
            self.documents[i] = doc
            self.doc_id_to_index[doc.id] = i 
            
            # Populate sparse tokens / BM25 structures
            tokens = self.tokenize(doc.content)
            self.doc_lengths[i] = len(tokens)
            total_length += len(tokens)
            
            term_freqs = {}
            for token in tokens:
                term_freqs[token] = term_freqs.get(token, 0) + 1
                if token not in self.inverted_index:
                    self.inverted_index[token] = set()
                self.inverted_index[token].add(i)
            self.doc_term_freqs[i] = term_freqs

        if len(documents) > 0:
            self.avg_doc_length = total_length / len(documents)

        # Generate dense embeddings using GoogleGenerativeAIEmbeddings
        texts = [doc.content for doc in documents]
        raw_embeddings = self.embeddings_model.embed_documents(texts)
        embeddings = np.array(raw_embeddings).astype('float32')
        faiss.normalize_L2(embeddings)
        dimension = embeddings.shape[1]
        self.index = VectorIndex(dimension, self.index_type)
        self.index.add(embeddings)

    def score_document(self, query_terms: List[str], doc_id: int) -> float:
        """Simple BM25 / TF scoring implementation for sparse retrieval."""
        score = 0.0
        doc_len = self.doc_lengths.get(doc_id, 1)
        term_freqs = self.doc_term_freqs.get(doc_id, {})
        
        for term in query_terms:
            if term in term_freqs:
                tf = term_freqs[term]
                idf = math.log(1.0 + (len(self.documents) - len(self.inverted_index.get(term, set())) + 0.5) / (len(self.inverted_index.get(term, set())) + 0.5))
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * (doc_len / self.avg_doc_length))
                score += idf * (numerator / denominator)
        return score

    def sparse_retrieval(self, query: str, top_k: int = 10) -> List[RetrievalResult]:
        """Search for relevant documents using sparse matching."""
        query_terms = self.tokenize(query)
        candidates = set()
        for term in query_terms:
            candidates.update(self.inverted_index.get(term, set()))
            
        scores = []
        for doc_id in candidates:
            score = self.score_document(query_terms, doc_id)
            scores.append((doc_id, score))
            
        scores.sort(key=lambda x: x[1], reverse=True)
        return [RetrievalResult(document=self.documents[doc_id], score=score) for doc_id, score in scores[:top_k]]

    def dense_retrieve(self, query: str, context: MarketContext, top_k: int = 10) -> List[RetrievalResult]:
        """Search for relevant documents using FAISS vector similarity."""
        if not self.index:
            return []
        query_embedding = self.embeddings_model.embed_query(query)
        q_vec = np.array([query_embedding]).astype('float32')
        faiss.normalize_L2(q_vec)
        
        distances, indices = self.index.search(q_vec, min(top_k, len(self.documents)))
        results = []
        for idx, score in zip(indices[0], distances[0]):
            if idx != -1 and idx in self.documents:
                results.append(RetrievalResult(document=self.documents[idx], score=float(score)))
        return results

    def hybrid_retrieve(self, query: str, context: MarketContext) -> List[Document]:
        dense_results = self.dense_retrieve(query, context, top_k=self.top_k)
        sparse_results = self.sparse_retrieval(query, top_k=self.top_k)
        
        unique_docs: Dict[str, Document] = {}
        for r in dense_results + sparse_results:
            unique_docs[r.document.id] = r.document
        return list(unique_docs.values())

    def _parse_json_response(self, content: Any) -> Any:
        """Helper to parse JSON from LLM markdown blocks, strings, or lists."""
        if isinstance(content, list):
            # Extract text elements if content is returned as a list of blocks
            text_parts = []
            for item in content:
                if isinstance(item, str):
                    text_parts.append(item)
                elif isinstance(item, dict) and "text" in item:
                    text_parts.append(item["text"])
            cleaned = "".join(text_parts).strip()
        elif isinstance(content, str):
            cleaned = content.strip()
        else:
            cleaned = str(content).strip()

        if cleaned.startswith("```json"):
            cleaned = cleaned[7:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        return json.loads(cleaned.strip())

    def evaluate(self, retrieved_docs: List[Document], current_query: str):
        docs_text = "\n---\n".join([doc.content for doc in retrieved_docs]) if retrieved_docs else "No documents retrieved."
        prompt = f"""
        Market Context: {self.context.to_string()}
        Query: {current_query}
        Retrieved Documents:
        {docs_text}

        Evaluate if the retrieved documents provide mathematically sufficient information to assess market impact.
        Return a confidence score alpha between 0 and 1. Return a JSON array with objects of the form:
        [ {{ "confidence_score": 0.85, "reasoning": "explain why the confidence score" }} ]
        """
        response = self.llm.invoke(prompt)
        try:
            data = self._parse_json_response(response.content)
            if isinstance(data, list) and len(data) > 0:
                self.retrieval_evaluation.confidence_score = float(data[0].get("confidence_score", 0.0))
                self.retrieval_evaluation.reasoning = data[0].get("reasoning", "")
        except Exception as e:
            print(f"Error parsing evaluation response: {e}")
            self.retrieval_evaluation.confidence_score = 0.0

    def reformulate(self, current_query: str):
        prompt = f"""
        Confidence Score: {self.retrieval_evaluation.confidence_score}
        Query: {current_query}
        The confidence score is lower than {self.threshold}. Reformulate the query to retrieve missing evidence.
        Return a JSON array with objects of the form:
        [ {{ "reformulate": "reformulated query to retrieve missing evidence" }} ]
        """
        response = self.llm.invoke(prompt)
        try:
            data = self._parse_json_response(response.content)
            if isinstance(data, list) and len(data) > 0:
                self.retrieval_evaluation.reformulate = data[0].get("reformulate", current_query)
        except Exception as e:
            print(f"Error parsing reformulation response: {e}")
            self.retrieval_evaluation.reformulate = current_query

    def synthesize_and_extract(self, retrieved_docs: List[Document]):
        docs_text = "\n---\n".join([doc.content for doc in retrieved_docs])
        prompt = f"""
        Current Market Context: {self.context.to_string()}

        Verified Documents:
        {docs_text}

        Instructions:
        1. Deduplicate conflicting statements.
        2. Extract strict numerical features:
        - Escore: [fear, greed, panic] scores (0.0 to 1.0).
        - Bscore: [buying_trend, selling_trend, holding_trend].
        - Nmatrix: 2x2 numerical matrix representing market condition numbers.
        Return a JSON array with objects of the form:
        [ {{ "Escore": [0.1, 0.2, 0.3], "Bscore": [0.4, 0.5, 0.6], "Nmatrix": [[1.0, 0.0], [0.0, 1.0]] }} ]
        """
        response = self.llm.invoke(prompt)
        try:
            data = self._parse_json_response(response.content)
            if isinstance(data, list) and len(data) > 0:
                self.structured_extraction.Escore = data[0].get("Escore", [0.0, 0.0, 0.0])
                self.structured_extraction.Bscore = data[0].get("Bscore", [0.0, 0.0, 0.0])
                self.structured_extraction.Nmatrix = data[0].get("Nmatrix", [[0.0, 0.0], [0.0, 0.0]])
        except Exception as e:
            print(f"Error parsing synthesis response: {e}")
            
        return self.structured_extraction

    def semantic_extraction(self, query: str, max_iterations: int = 3):
        current_query = query
        retrieved_docs: List[Document] = []
        reformulated = query
        
        for iteration in range(max_iterations):
            retrieved_docs = self.hybrid_retrieve(current_query, self.context)
            self.evaluate(retrieved_docs, current_query)
            alpha = self.retrieval_evaluation.confidence_score
            
            if alpha >= self.threshold:
                print("Sufficient evidence found.")
                break
            
            self.reformulate(current_query)
            reformulated = self.retrieval_evaluation.reformulate
            print(f"Reformulating query to: {reformulated}")
            current_query = reformulated
            
        return self.synthesize_and_extract(retrieved_docs)