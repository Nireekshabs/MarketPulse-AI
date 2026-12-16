from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error,mean_squared_error,accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from joblib import dump
from arch import arch_model
from preprocess import ROOT,OUT,build

def main():
    if not OUT.exists():build()
    df=pd.read_csv(OUT,parse_dates=['Date']).sort_values('Date').reset_index(drop=True)
    modeldir=ROOT/'models';modeldir.mkdir(exist_ok=True)
    price=df['Price'].to_numpy(dtype=float);split=int(len(price)*.8);lookback=30
    # Fit scaler exclusively on training prices; windows may use earlier history.
    scaler=MinMaxScaler().fit(price[:split].reshape(-1,1))
    scaled=scaler.transform(price.reshape(-1,1)).ravel()
    X=[];y=[];indices=[]
    for i in range(lookback,len(price)):
        X.append(scaled[i-lookback:i]);y.append(scaled[i]);indices.append(i)
    X=np.array(X);y=np.array(y);indices=np.array(indices)
    train=indices<split;test=~train
    Xtr=X[train].reshape(-1,lookback,1);Xte=X[test].reshape(-1,lookback,1)
    from tensorflow import keras
    keras.utils.set_random_seed(42)
    net=keras.Sequential([keras.layers.Input(shape=(lookback,1)),keras.layers.LSTM(32),keras.layers.Dense(1)])
    net.compile(optimizer='adam',loss='mse')
    net.fit(Xtr,y[train],epochs=12,batch_size=32,validation_split=.1,shuffle=False,verbose=1)
    pred=scaler.inverse_transform(net.predict(Xte,verbose=0)).ravel()
    actual=price[indices[test]];prev=price[indices[test]-1]
    naive=prev.copy()
    reg=LinearRegression().fit(X[train],y[train]);regpred=scaler.inverse_transform(reg.predict(X[test]).reshape(-1,1)).ravel()
    net.save(modeldir/'lstm.keras');dump(scaler,modeldir/'scaler.joblib')
    pd.DataFrame({'Date':df['Date'].iloc[indices[test]].dt.strftime('%Y-%m-%d').to_numpy(),'Actual':actual,'LSTM':pred,'Naive':naive,'LinearRegression':regpred}).to_csv(ROOT/'outputs/predictions.csv',index=False)
    def scores(p):return {'MAE':round(float(mean_absolute_error(actual,p)),4),'RMSE':round(float(np.sqrt(mean_squared_error(actual,p))),4),'Direction_Accuracy':round(float(np.mean((p>prev)==(actual>prev))),4)}
    metrics={'LSTM':scores(pred),'Naive':scores(naive),'LinearRegression':scores(regpred)}
    # Train RF on features available at day t to predict next-day movement.
    features=['Return','SMA_20','SMA_50','RSI_14','MACD','Rolling_Vol_20']
    work=df.copy();work['Next_Up']=(work['Price'].shift(-1)>work['Price']).astype(int)
    work=work.iloc[:-1].dropna(subset=features)
    rf_train=work.index<split-1;rf_test=work.index>=split-1
    rf=RandomForestClassifier(n_estimators=150,max_depth=6,min_samples_leaf=5,random_state=42)
    rf.fit(work.loc[rf_train,features],work.loc[rf_train,'Next_Up'])
    metrics['RandomForest']={'Next_Day_Direction_Accuracy':round(float(accuracy_score(work.loc[rf_test,'Next_Up'],rf.predict(work.loc[rf_test,features]))),4)}
    dump({'model':rf,'features':features},modeldir/'random_forest.joblib')
    # One-step out-of-sample GARCH forecasts with expanding-history refits at intervals.
    returns=(100*df['LogReturn']).replace([np.inf,-np.inf],np.nan).dropna()
    test_idx=np.arange(split,len(df));vol_rows=[]
    for i in test_idx[::5]:
        history=returns.loc[returns.index<i].dropna()
        if len(history)<200:continue
        try:
            fit=arch_model(history,vol='GARCH',p=1,q=1,mean='Constant',dist='normal',rescale=False).fit(disp='off',show_warning=False)
            sigma=float(np.sqrt(fit.forecast(horizon=1,reindex=False).variance.iloc[-1,0]))
            vol_rows.append({'Date':df.loc[i,'Date'].strftime('%Y-%m-%d'),'Forecast_Daily_Vol_Pct':sigma})
        except Exception as exc:print('GARCH warning:',exc)
    pd.DataFrame(vol_rows,columns=['Date','Forecast_Daily_Vol_Pct']).to_csv(ROOT/'outputs/garch_forecast.csv',index=False)
    metrics['GARCH']={'Forecast_Points':len(vol_rows),'Note':'Expanding-window one-day forecasts, sampled every 5 trading days; no full volatility accuracy score yet'}
    (ROOT/'outputs/metrics.json').write_text(json.dumps(metrics,indent=2))
    print('Model training completed. Metrics:',json.dumps(metrics,indent=2))
if __name__=='__main__':main()
