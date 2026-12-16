from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).parent
SRC=ROOT/'data/raw/ADANIPORTS.csv'
OUT=ROOT/'data/processed/adaniports_features.csv'
def build():
    df=pd.read_csv(SRC,parse_dates=['Date']).sort_values('Date').drop_duplicates('Date').reset_index(drop=True)
    df['Price']=pd.to_numeric(df['Last'],errors='coerce')
    df=df.loc[df['Price'].gt(0)].copy()
    df['Return']=df['Price'].pct_change()
    df['LogReturn']=np.log(df['Price']).diff()
    for n in (20,50):
        df[f'SMA_{n}']=df['Price'].rolling(n).mean()
    df['EMA_20']=df['Price'].ewm(span=20,adjust=False).mean()
    std=df['Price'].rolling(20).std()
    df['BB_Upper']=df['SMA_20']+2*std
    df['BB_Lower']=df['SMA_20']-2*std
    delta=df['Price'].diff(); gain=delta.clip(lower=0); loss=(-delta.clip(upper=0))
    avg_gain=gain.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    avg_loss=loss.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    rs=avg_gain/avg_loss.replace(0,np.nan)
    df['RSI_14']=100-100/(1+rs)
    fast=df['Price'].ewm(span=12,adjust=False).mean();slow=df['Price'].ewm(span=26,adjust=False).mean()
    df['MACD']=fast-slow;df['MACD_Signal']=df['MACD'].ewm(span=9,adjust=False).mean()
    df['Rolling_Vol_20']=df['LogReturn'].rolling(20).std()*np.sqrt(252)
    df['Cum_Return']=(1+df['Return'].fillna(0)).cumprod()-1
    df['Drawdown']=df['Price']/df['Price'].cummax()-1
    df['Anomaly_Z']=((df['Return']-df['Return'].rolling(30).mean())/df['Return'].rolling(30).std()).abs()
    df['Anomaly']=df['Anomaly_Z']>3
    df['Trend']=np.where(df['SMA_20']>df['SMA_50'],'Bullish','Bearish')
    df['Risk_Regime']=np.where(df['Rolling_Vol_20']>df['Rolling_Vol_20'].expanding(min_periods=60).median(),'Higher volatility','Lower volatility')
    OUT.parent.mkdir(parents=True,exist_ok=True);df.to_csv(OUT,index=False)
    print(f'Saved {len(df)} rows to {OUT}')
    print('Last date:',df['Date'].iloc[-1].date(),'Price:',df['Price'].iloc[-1]);return df
if __name__=='__main__':build()
