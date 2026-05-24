import akshare as ak
import pandas as pd
import time

all_dfs = []
ranges = [
    ('20150101', '20171231'),
    ('20180101', '20191231'),
    ('20200101', '20211231'),
    ('20220101', '20241231'),
]

for start, end in ranges:
    try:
        df = ak.stock_zh_a_daily(symbol='sh600519', start_date=start, end_date=end, adjust='qfq')
        print(f'{start}-{end}: {len(df)} rows')
        all_dfs.append(df)
        time.sleep(1)
    except Exception as e:
        print(f'{start}-{end}: FAILED - {str(e)[:100]}')
        time.sleep(3)

if all_dfs:
    combined = pd.concat(all_dfs).drop_duplicates(subset='date').sort_values('date')
    print(f'Total: {len(combined)} unique trading days')
    first_date = combined.iloc[0]['date']
    last_date = combined.iloc[-1]['date']
    print(f'Range: {first_date} to {last_date}')
    
    df_out = combined[['date','close','high','low','volume']].copy()
    
    outpath = r'C:\Users\13918\.qclaw\workspace-math-science\projects\local-dimension-factor\data\600519_daily.csv'
    df_out.to_csv(outpath, index=False, encoding='utf-8-sig')
    print(f'Saved to {outpath}')
