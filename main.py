import pandas as pd
import numpy as np
import mlflow
import mlflow.xgboost
import optuna
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

from preprocessing.data_preprocessing import load_data, preprocess_data, feature_engineering
from model.model_training import train_model, evaluate_model, optimize_hyperparameters
from utils.visualization import plot_roc_curve, plot_confusion_matrix, plot_feature_importance, plot_shap_values, generate_report

mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_experiment("mlops_homework")

def main():
    with mlflow.start_run(run_name="main_experiment"):
        mlflow.set_tag("experiment_type", "hyperparameter_optimization")
        mlflow.set_tag("model_type", "xgboost")
        mlflow.set_tag("dataset", "synthetic_classification")
        
        df = load_data()
        X_train, X_test, y_train, y_test, scaler = preprocess_data(df)
        X_train_eng, X_test_eng = feature_engineering(X_train, X_test)
        
        X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
            X_train_eng, y_train, test_size=0.2, random_state=42, stratify=y_train
        )
        
        best_params, best_score = optimize_hyperparameters(
            X_train_split, y_train_split, X_val_split, y_val_split, n_trials=10
        )
        
        mlflow.log_params(best_params)
        mlflow.log_metric("best_validation_auc", best_score)
        
        final_model = train_model(X_train_eng, y_train, X_val_split, y_val_split, best_params)
        
        accuracy, auc, y_pred, y_proba = evaluate_model(final_model, X_test_eng, y_test)
        
        mlflow.log_metric("test_accuracy", accuracy)
        mlflow.log_metric("test_auc", auc)
        
        feature_names = [f'feature_{i}' for i in range(15)] + ['sum_features', 'mean_features', 'max_features']
        
        plot_roc_curve(y_test, y_proba, 'roc_curve.png')
        plot_confusion_matrix(y_test, y_pred, 'confusion_matrix.png')
        plot_feature_importance(final_model, feature_names, 'feature_importance.png')
        plot_shap_values(final_model, X_test_eng[:100], 'shap_summary.png')
        
        mlflow.log_artifact('roc_curve.png')
        mlflow.log_artifact('confusion_matrix.png')
        mlflow.log_artifact('feature_importance.png')
        mlflow.log_artifact('shap_summary.png')
        
        metrics = {'accuracy': accuracy, 'auc': auc}
        report = generate_report(y_test, y_pred, y_proba, metrics, 'report.json')
        mlflow.log_artifact('report.json')
        
        mlflow.xgboost.log_model(final_model, "model")
        
        mlflow.set_tag("status", "completed")
        mlflow.set_tag("best_auc", f"{auc:.3f}")
        
        print(f"Test Accuracy: {accuracy:.3f}")
        print(f"Test AUC: {auc:.3f}")
        print(f"Best Parameters: {best_params}")

if __name__ == "__main__":
    main()
