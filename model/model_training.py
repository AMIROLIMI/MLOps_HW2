import xgboost as xgb
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
import optuna
import optuna.visualization as vis
import mlflow
import mlflow.xgboost
import matplotlib.pyplot as plt
import logging

logger = logging.getLogger(__name__)

def check_gpu_availability():
    try:
        import subprocess
        result = subprocess.run(['nvidia-smi'], capture_output=True, text=True)
        if result.returncode != 0:
            logger.warning("nvidia-smi не найден - GPU недоступен")
            return False
        
        test_model = xgb.XGBClassifier(tree_method='gpu_hist', gpu_id=0, n_estimators=1)
        logger.info("GPU успешно обнаружен и доступен для XGBoost")
        return True
    except Exception as e:
        logger.warning(f"GPU недоступен для XGBoost: {e}")
        return False

def train_model(X_train, y_train, X_val, y_val, params):
    gpu_available = check_gpu_availability()
    
    if gpu_available:
        logger.info("[GPU] Используется GPU для обучения модели")
        params['tree_method'] = 'gpu_hist'
        params['gpu_id'] = 0
    else:
        logger.info("[CPU] GPU недоступен, используется CPU для обучения модели")
        params['tree_method'] = 'hist'
    
    model = xgb.XGBClassifier(**params)
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    
    return accuracy, auc, y_pred, y_proba

def optimize_hyperparameters(X_train, y_train, X_val, y_val, n_trials=4):
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 50, 150),
            'max_depth': trial.suggest_int('max_depth', 3, 6),
            'learning_rate': trial.suggest_float('learning_rate', 0.05, 0.2),
            'subsample': trial.suggest_float('subsample', 0.7, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.7, 1.0)
        }
        
        model = train_model(X_train, y_train, X_val, y_val, params)
        accuracy, auc, _, _ = evaluate_model(model, X_val, y_val)
        
        return auc
    
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials)
    fig1 = vis.plot_parallel_coordinate(study)
    fig1.write_image("optuna_parallel_coordinates.png")

    fig2 = vis.plot_optimization_history(study)
    fig2.write_image("optuna_optimization_history.png")

    mlflow.log_artifact("optuna_parallel_coordinates.png")
    mlflow.log_artifact("optuna_optimization_history.png")

    return study.best_params, study.best_value
