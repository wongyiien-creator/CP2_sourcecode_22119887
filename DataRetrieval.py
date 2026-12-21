import pandas as pd

class Dataset:
    df = pd.DataFrame
    X = pd.DataFrame
    y = pd.DataFrame

    def __init__(self, df, X, y):
        self.df = df
        self.X = X
        self.y = y

class DataRetrieval: 
    def import_data(self, dataset: str):
        match dataset:
            case 'kfn':
                df = pd.read_csv(r'C:\Users\WCW\OneDrive\Documents\School\Y3_Sem2\CP2\CP2\csv\kaggle_fake_news_FULL.csv')
                df.head()
                
                df = df.drop(columns='prg')
                #remove rows with missing value
                df = df.dropna()
                
                X = df[['title', 'text']]
                y = df['label']
                dt = Dataset(df=df, X=X, y=y)
                return dt
            case 'nsr':
                df = pd.read_csv(r'C:\Users\WCW\OneDrive\Documents\School\Y3_Sem2\CP2\CP2\csv\news_sentiment_raw.csv')
                df.head()
                
                df = df[['date', 'title', 'description', 'source_weight']]
                #remove rows with missing value
                df = df.dropna()
                #Get data from January 2022 to April 2026
                df['date'] = pd.to_datetime(df['date'], dayfirst=True)
                df = df.loc[(df['date'] >= '2022-01-01') & (df['date'] < '2026-04-01')]
        
                return df
            case 'mp':
                df = pd.read_csv(r'C:\Users\WCW\OneDrive\Documents\School\Y3_Sem2\CP2\CP2\csv\market_prices.csv')
                df.head()
                
                columns = [
                "date",
                "spy_open",
                "spy_high",
                "spy_low",
                "spy_close",
                "spy_volume",
                "spy_return_1d",
                "spy_gap_pct",
                "spy_range_pct",
                "spy_return_5d",
                "spy_return_20d",
                "vix_close",
                "vix_pct_chg",
                "market_direction",
                ]
                
                df = df[columns]
                #remove rows with missing value
                df = df.dropna()
                #Get data from January 2022 to April 2026
                df['date'] = pd.to_datetime(df['date'], dayfirst=True)
                df = df.loc[(df['date'] >= '2022-01-01') & (df['date'] < '2026-04-01')]
                return df
            case 'yc':
                df = pd.read_csv(r'C:\Users\WCW\OneDrive\Documents\School\Y3_Sem2\CP2\CP2\csv\yield_curve.csv')
                df.head()
                
                columns = [
                "date",
                "gs10",
                "gs2",
                "gs3m",
                "gs1",
                "gs5",
                "gs30",
                "t10y2y",
                "t10y3m",
                "t10y2y_inverted",
                "t10y3m_inverted",
                ]
                
                df = df[columns] 
                #remove rows with missing value
                df = df.dropna()
                #Get data from January 2022 to April 2026
                df['date'] = pd.to_datetime(df['date'], dayfirst=True)
                df = df.loc[(df['date'] >= '2022-01-01') & (df['date'] < '2026-04-01')]
                return df
            case 'mi':
                df = pd.read_csv(r'C:\Users\WCW\OneDrive\Documents\School\Y3_Sem2\CP2\CP2\csv\macro_indicators.csv')
                df.head()
                
                columns = [
                "date",
                "unemployment_rate",    
                "initial_claims",       
                "unemp_3m_avg",         
                "sahm_rule_indicator", 
                "sahm_triggered",      
                "claims_yoy_pct",    
                "cpi_all_items",        
                "core_cpi",            
                "core_pce",           
                "cpi_yoy_pct",         
                "core_cpi_yoy_pct",    
                "core_pce_yoy_pct",  
            ]   
                df = df[columns]  
                #remove rows with missing value
                df = df.dropna()
                #Get data from January 2022 to April 2026
                df['date'] = pd.to_datetime(df['date'], dayfirst=True)
                df = df.loc[(df['date'] >= '2022-01-01') & (df['date'] < '2026-04-01')]
                
                return df
            case _:
                return None



        