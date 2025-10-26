import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, confusion_matrix, roc_auc_score, classification_report
import shap
import json
import numpy as np

def plot_roc_curve(y_test, y_proba, save_path='roc_curve.png'):
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()

def plot_confusion_matrix(y_test, y_pred, save_path='confusion_matrix.png'):
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(save_path)
    plt.close()

def plot_feature_importance(model, feature_names, save_path='feature_importance.png'):
    importance = model.feature_importances_
    
    plt.figure(figsize=(10, 8))
    indices = np.argsort(importance)[::-1][:15]
    plt.title('Feature Importance')
    plt.bar(range(len(indices)), importance[indices])
    plt.xticks(range(len(indices)), [feature_names[i] for i in indices], rotation=45)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_shap_values(model, X_test, save_path='shap_summary.png'):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_test, show=False)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def generate_report(y_test, y_pred, y_proba, metrics, save_path='report.json'):
    report = {
        'accuracy': float(metrics['accuracy']),
        'auc': float(metrics['auc']),
        'classification_report': classification_report(y_test, y_pred, output_dict=True)
    }
    
    with open(save_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    return report
