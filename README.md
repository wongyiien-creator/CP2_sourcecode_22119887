# FINFORECAST AI

## Project Description
Accurate stock price forecasting is crucial for financial risk management and market stabilization. However traditional statistical models and deep learning architectures struggle to navigate the noisy, non-linear market environments. Existing deep learning forecasting models suffers from three core limitations: (1) contextual blindness towards macroeconomic and qualitative news factors, (2) opaque "black-box" decision-making that limits transparency and interpretability and (3) feature rigidity from static fusion techniques that are unable to adapt to market volatility.

To resolve these challenges, this study proposes a context-aware hybrid architecture. The architecture integrates an Information Credibility Filter for news validation and an LLM Semantic Extraction Layer for sentiment extraction. Furthermore, this study also included a Dynamic Feature-Gating Fusion Layer that adaptively weights technical, macroeconomic, and sentiment signals. The fused representations are then ingested into a Structured State Space Model (SSM) for recursive sequence forecasting and interpreted with an Explainable AI (XAI). To ensure a better user experience, a simple web application is developed to display the stock price forecast and feature importance rank. 

The proposed architecture was trained and evaluated on a 5-year chronological dataset (2022–2026) covering S&P 500, NASDAQ, and VIX market data, along with macroeconomic indicators and financial news. Experiments include running 30 independent runs using a 70:15:15 sequential train-validation-test split, comparing against standard baselines, and ablation studies that assessed the impact of integrating sentiment features and dynamic feature-gating fusion, while the surrogate local R^2 scores and feature degradation tests evaluated the accuracy and stability of the LIME explainability layer.

Overall, this study aims to demonstrate that context-aware gated fusion with state-space modelling can enhance predictive accuracy while providing interpretable explanations for the forecast.

## Architecture
<img width="2022" height="676" alt="CP1-Page-1" src="https://github.com/user-attachments/assets/86f58783-2b1c-40fe-87ad-b9f9771ed64a" />

## Technical Stack 
- Language: Python
- Deep Learning and Machine Learning Engine: PyTorch and scikit-learn 
-	Natural Language Processing (NLP): Gemini
-	Explainable AI (XAI): LIME 
- Backend: FastAPI
-	Frontend: HTML5, CSS3 and JavaScript along with Jinja2 templating
- Storage: Firebase and Parquet

## Results
- To see the results for the model evaluation, check output.txt

## Installation Steps
### Prerequisites
- Python 3.10 or later
- A Google Gemini API key from Google AI Studio
- A Firebase service account key

### 1. Get the Project
git clone <https://github.com/wongyiien-creator/CP2_sourcecode_22119887>
cd CP2

### 2. Create Virtual Environment
python -m venv .venv
.venv\Scripts\activate

### 3. Install Dependencies
pip install -r requirements.txt

### 4. Set the Gemini API Key
$env:GOOGLE_API_KEY = "your-api-key"

### Add the Firebase Key
Put your Firebase service account key in the project root as serviceAccountKey.json

### Check the Data Paths
Open DataRetrieval.py and change the CSV paths to your local path.

### Run Project 
python MainController.py

### Run 12-Month Forecast (no tests)
python Forecast.py

This writes the forecast log to Forecast.log and the dashboard data to pipeline_results.json.

**To start the  web dashboard:**

uvicorn web_interface.app:app --host 127.0.0.1 --port 8000 

Then open http://127.0.0.1:8000 in a browser.





