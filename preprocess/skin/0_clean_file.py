import pandas as pd

df = pd.read_csv('./data/SkinCAP/skincap_v240623.csv')

#df = pd.read_csv('skincap_v240623.csv')

df = df[['skincap_file_path', 'disease', 'caption_zh_polish_en']]#只要这三列数据

df.to_csv('output_file.csv', index=False)