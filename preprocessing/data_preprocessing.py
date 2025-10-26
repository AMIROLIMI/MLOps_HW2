import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

def load_data():
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=500, n_features=8, n_informative=5, 
                              n_redundant=2, n_repeated=1, random_state=42)
    df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(8)])
    df['target'] = y
    return df

def preprocess_data(df):
    X = df.drop('target', axis=1)
    y = df['target']
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    
    return X_train, X_test, y_train, y_test, scaler

def feature_engineering(X_train, X_test):
    X_train_eng = np.column_stack([
        X_train, 
        np.sum(X_train[:, :3], axis=1),    
        np.mean(X_train[:, 3:6], axis=1),   
        np.max(X_train[:, 6:8], axis=1)  
    ])
    
    X_test_eng = np.column_stack([
        X_test,  
        np.sum(X_test[:, :3], axis=1),     
        np.mean(X_test[:, 3:6], axis=1),   
        np.max(X_test[:, 6:8], axis=1)      
    ])
    
    return X_train_eng, X_test_eng
