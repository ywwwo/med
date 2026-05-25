import pandas as pd

# 1. 读取步骤 0 清洗后的完整数据 (这里面包含了所有的疾病，没有被截断)
# 如果你放在 preprocess/skin 目录下，直接读取当前目录的 output_file.csv
file_path = 'output_file.csv' 
df = pd.read_csv(file_path)

# 2. 统计宏观数据
total_samples = len(df)
unique_diseases = df['disease'].nunique()

print("="*40)
print("🩺 SkinCap 数据集全局体检报告")
print("="*40)
print(f"总图片/样本数 : {total_samples}")
print(f"总疾病种类数   : {unique_diseases} 种")
print("-" * 40)

# 3. 计算每种疾病的数量和占比
# value_counts() 会自动按照数量从多到少排序
disease_counts = df['disease'].value_counts()
disease_percentages = (disease_counts / total_samples) * 100

# 4. 把统计结果打包成一个漂亮的数据框 (DataFrame)
stats_df = pd.DataFrame({
    '疾病名称 (Disease)': disease_counts.index,
    '样本数量 (Count)': disease_counts.values,
    '占比 (Percentage %)': disease_percentages.values.round(3) # 保留3位小数
})

# 5. 在终端打印 Top 20 和 倒数 5 名（看看长尾效应有多夸张）
print("\n🔥 [Top 20 最常见疾病]")
print(stats_df.head(20).to_string(index=False))

print("\n🧊 [倒数 5 种最罕见疾病]")
print(stats_df.tail(5).to_string(index=False))

# 6. 保存完整报告到本地，方便你用 Excel 打开慢慢看
output_stats_file = 'disease_distribution_stats.csv'
stats_df.to_csv(output_stats_file, index=False)
print(f"\n✅ 完整的统计报告已保存至: {output_stats_file}")
print("="*40)