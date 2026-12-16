from pathlib import Path
import pandas as pd
p=Path(__file__).parent/'data/raw/ADANIPORTS.csv'
df=pd.read_csv(p)
print('Rows/columns:',df.shape)
print('Date range:',df['Date'].min(),'to',df['Date'].max())
print('Missing values:',df.isna().sum().to_dict())
print('Duplicate dates:',df['Date'].duplicated().sum())
print('Columns:',list(df.columns))
print(df[['Date','Prev Close','Last','Close','Open','Volume','Log_Return']].head(5).to_string(index=False))
print('IMPORTANT: Close/Open/Volume/Log_Return appear transformed; Last is the initial price proxy.')
