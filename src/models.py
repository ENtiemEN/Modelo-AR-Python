import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.tsa.stattools import acf, pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

# --- AR (ARIMA) Logic ---
def get_aic_bic_table(series, max_p=6):
    """Calcula AIC y BIC para órdenes 1 a max_p"""
    resultados = []
    best_p = 1
    min_aic = float('inf')

    for p in range(1, max_p + 1):
        try:
            # ARIMA(p, 0, 0) es equivalente a AR(p)
            model = sm.tsa.ARIMA(series, order=(p, 0, 0)).fit()
            resultados.append({"Orden AR": p, "AIC": round(model.aic, 2), "BIC": round(model.bic, 2)})
            
            if model.aic < min_aic:
                min_aic = model.aic
                best_p = p
        except:
            continue
            
    return pd.DataFrame(resultados), best_p

def fit_ar_model(series, p):
    """Entrena modelo final y retorna residuos y modelo"""
    model = sm.tsa.ARIMA(series, order=(p, 0, 0)).fit()
    return model

def check_residuals(residuals):
    """Calcula ACF de residuos y test Ljung-Box"""
    acf_vals = acf(residuals, nlags=20)
    lb_df = acorr_ljungbox(residuals, lags=[10], return_df=True)
    lb_pvalue = lb_df.iloc[0]['lb_pvalue']
    return acf_vals, lb_pvalue

def ar_train_test_predict(series, p, train_ratio=0.8):
    """División 80/20 y predicción"""
    n = len(series)
    train_size = int(n * train_ratio)
    
    train = series.iloc[:train_size]
    test = series.iloc[train_size:]
    
    # Entrenar en train
    model = sm.tsa.ARIMA(train, order=(p, 0, 0)).fit()
    
    # Forecasting dinámico usando predict con dynamic=True
    preds = model.predict(start=len(train), end=len(train)+len(test)-1, dynamic=True)
    preds.index = test.index
    
    # Métricas
    rmse = np.sqrt(mean_squared_error(test, preds))
    mae = mean_absolute_error(test, preds)
    
    return train, test, preds, rmse, mae

# --- Machine Learning Logic ---
def train_ml_models(series, max_lags=6, train_ratio=0.8):
    """Prepara lags, entrena RF y XGBoost y retorna predicciones"""
    df_ml = pd.DataFrame(series)
    col_name = series.name
    
    # Crear Lags
    features = []
    for lag in range(1, max_lags + 1):
        feat = f"lag{lag}"
        df_ml[feat] = df_ml[col_name].shift(lag)
        features.append(feat)
        
    df_ml = df_ml.dropna()
    
    X = df_ml[features]
    y = df_ml[col_name]
    
    # Split
    n = len(df_ml)
    split = int(n * train_ratio)
    
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    
    # 1. Random Forest
    rf = RandomForestRegressor(n_estimators=500, random_state=42)
    rf.fit(X_train, y_train)
    pred_rf = pd.Series(rf.predict(X_test), index=y_test.index)
    
    # 2. XGBoost
    xgb = XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=3, random_state=42)
    xgb.fit(X_train, y_train)
    pred_xgb = pd.Series(xgb.predict(X_test), index=y_test.index)
    
    return y_test, pred_rf, pred_xgb