import pandas as pd
import joblib
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report
from data_prep import load_and_preprocess_data

DATA_PATH = '../data/games.csv'
MODEL_PATH = '../models/nba_model.pkl'

def run_training():
    print("Veri işleme başlıyor (biraz zaman alabilir)...")
    df = load_and_preprocess_data(DATA_PATH)
    
    features = [
        'home_elo', 'away_elo', 
        'home_rest', 'away_rest', 
        'home_last_pts', 'home_last_win_pct', 
        'away_last_pts', 'away_last_win_pct'
    ]
    target = 'HOME_TEAM_WINS'
    
    X = df[features]
    y = df[target]
    
    split_index = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]
    
    print(f"Eğitim Seti: {X_train.shape}, Test Seti: {X_test.shape}")
    
    clf = GradientBoostingClassifier(
        n_estimators=200, 
        learning_rate=0.05, 
        max_depth=3, 
        random_state=42
    )
    clf.fit(X_train, y_train)
    
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    
    print(f"\nModel Accuracy: {acc:.4f}")
    print(classification_report(y_test, preds))
    
    print("\nÖzellik Önem Düzeyleri:")
    importances = pd.Series(clf.feature_importances_, index=features).sort_values(ascending=False)
    print(importances)
    
    joblib.dump(clf, MODEL_PATH)
    print(f"Model kaydedildi: {MODEL_PATH}")

if __name__ == "__main__":
    run_training()