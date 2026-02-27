from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

def compute_metrics(y_true, y_pred, class_names):
    print(classification_report(y_true, y_pred, target_names=class_names))
    return confusion_matrix(y_true, y_pred)