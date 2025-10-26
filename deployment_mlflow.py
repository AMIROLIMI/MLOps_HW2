import mlflow
import mlflow.xgboost
import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import xgboost as xgb

mlflow.set_tracking_uri("file:./mlruns")

def load_and_preprocess():
    X, y = make_classification(n_samples=500, n_features=15, n_informative=10, 
                              n_redundant=3, random_state=42)
    df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(15)])
    df['target'] = y
    
    X = df.drop('target', axis=1)
    y = df['target']
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    
    X_train_eng = np.column_stack([
        X_train,
        np.sum(X_train[:, :3], axis=1),
        np.mean(X_train[:, 3:6], axis=1),
        np.max(X_train[:, 6:9], axis=1)
    ])
    
    X_test_eng = np.column_stack([
        X_test,
        np.sum(X_test[:, :3], axis=1),
        np.mean(X_test[:, 3:6], axis=1),
        np.max(X_test[:, 6:9], axis=1)
    ])
    
    return X_train_eng, X_test_eng, y_train, y_test

def deploy_model():
    with mlflow.start_run(run_name="deployment"):
        mlflow.set_tag("experiment_type", "model_deployment")
        mlflow.set_tag("model_type", "xgboost")
        mlflow.set_tag("dataset", "synthetic_classification")
        mlflow.set_tag("deployment_stage", "production")
        
        X_train, X_test, y_train, y_test = load_and_preprocess()
        
        model = xgb.XGBClassifier(
            n_estimators=150,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method='gpu_hist',
            gpu_id=0,
            random_state=42
        )
        
        model.fit(X_train, y_train)
        
        accuracy = model.score(X_test, y_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(y_test, y_proba)
        
        mlflow.log_param("n_estimators", 150)
        mlflow.log_param("max_depth", 6)
        mlflow.log_param("learning_rate", 0.1)
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("auc", auc)
        
        mlflow.xgboost.log_model(model, "production_model")
        
        model_version = mlflow.register_model(
            f"runs:/{mlflow.active_run().info.run_id}/production_model",
            "ProductionModel"
        )
        
        mlflow.set_tag("model_version", model_version.version)
        mlflow.set_tag("status", "deployed")
        
        print(f"Model registered with version: {model_version.version}")
        print(f"Model URI: {model_version.name}/{model_version.version}")
        
        return model_version

if __name__ == "__main__":
    deploy_model()
