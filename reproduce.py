"""Minimal MOOSY-32 Extra Trees vs Random Forest reproduction.
Run from repository root after placing the two original HDF5 files in data/.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, classification_report
from sklearn.pipeline import Pipeline

FEATURES = [
    'el75','std','moda','media','mediana','iqr','cv','V40','V60','Vmax',
    'V100','V120','difBA','difBC','difBD','difBE','slopeAB','slopeBC',
    'slopeAD','slopeDE','slopeEC','slopeBE','slopeDB','asimetria',
    'Met','IsoB','Hidro','Etan','CO'
]

def load(split):
    frame = pd.read_hdf(Path('data') / f'CaP-PBH-40{split}.h5', key='/df1')
    missing = set(FEATURES + ['target']) - set(frame.columns)
    if missing:
        raise ValueError(f'Missing columns in {split}: {sorted(missing)}')
    if frame['target'].isna().any():
        raise ValueError(f'Missing target labels in {split}; audit before proceeding')
    X = frame[FEATURES].apply(pd.to_numeric, errors='coerce')
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.mask(X.abs() > 1e20)
    y = frame['target'].astype(int).to_numpy()
    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError('Expected binary labels 0=BPH, 1=CaP')
    return X, y

def main():
    X_train, y_train = load('train')
    X_test, y_test = load('test')
    models = {
        'Extra Trees': ExtraTreesClassifier(
            n_estimators=1000, max_depth=None, min_samples_leaf=1,
            max_features='sqrt', bootstrap=False, random_state=42, n_jobs=-1),
        'Random Forest': RandomForestClassifier(
            n_estimators=500, max_depth=20, min_samples_leaf=1,
            max_features='sqrt', bootstrap=True, random_state=42, n_jobs=-1)
    }
    Path('results').mkdir(exist_ok=True)
    predictions = pd.DataFrame({'test_row': np.arange(len(y_test)), 'true_label': y_test})
    rows = []
    for name, estimator in models.items():
        pipeline = Pipeline([('imputer', SimpleImputer(strategy='median')),
                             ('model', estimator)])
        pipeline.fit(X_train, y_train)
        prob = pipeline.predict_proba(X_test)[:, 1]
        pred = (prob >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
        print(f'\n{name}\n', confusion_matrix(y_test, pred, labels=[0, 1]))
        print(classification_report(y_test, pred, digits=4, zero_division=0))
        rows.append({'model': name, 'accuracy': accuracy_score(y_test, pred),
                     'roc_auc': roc_auc_score(y_test, prob),
                     'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp})
        key = 'et' if name == 'Extra Trees' else 'rf'
        predictions[f'{key}_prob_CaP'] = prob
        predictions[f'{key}_pred'] = pred
    pd.DataFrame(rows).to_csv('results/metrics.csv', index=False)
    predictions.to_csv('results/test_predictions.csv', index=False)
    print('\nSaved results/metrics.csv and results/test_predictions.csv')

if __name__ == '__main__':
    main()
