#初始的划分————训练集：测试集=8:2
# import pandas as pd
# from sklearn.model_selection import train_test_split

# df = pd.read_csv('./final_50_file.csv')

# label_columns = df.columns[2:]

# train_df = pd.DataFrame()
# test_df = pd.DataFrame()
# test_df = pd.DataFrame()

# for label in label_columns:
#     positive_samples = df[df[label] == 1]
    
#     test_sample = positive_samples.sample(n=1)
#     test_df = pd.concat([test_df, test_sample])
    
#     df = df.drop(test_sample.index)

# train_df, temp_test_df = train_test_split(df, test_size=0.2, random_state=42)

# test_df = pd.concat([test_df, temp_test_df])

# headers = test_df.columns.tolist()
# for i in headers:
#     print(f"\"{i}\",")

# train_df.to_csv('./skincap_50_train_set.csv', index=False)
# test_df.to_csv('./skincap_50_test_set.csv', index=False)

# preprocess/skin/3_split_train_test.py
import os
import argparse
import random
import pandas as pd
from sklearn.model_selection import train_test_split

# ==========================================
# 1. 配置命令行参数 (让代码更灵活，不用每次进代码改数字)
# ==========================================
parser = argparse.ArgumentParser()
parser.add_argument('--input', default='./final_50_file.csv') # 输入的上一步处理好的数据
parser.add_argument('--img_root', default=None)               # 图片的根目录(用于修复相对路径)
parser.add_argument('--val_ratio', type=float, default=0.1)   # 验证集比例 (默认 10%)
parser.add_argument('--test_ratio', type=float, default=0.1)  # 测试集比例 (默认 10%)
parser.add_argument('--out_dir', default='./splits')          # 切分后文件的保存文件夹
parser.add_argument('--seed', type=int, default=42)           # 随机种子，确保每次跑切分结果完全一样
args = parser.parse_args()

# 固定随机种子，保证实验的可重复性
random.seed(args.seed)

# 读取包含 50 种疾病二值化标签的 CSV，统一读成字符串类型防止后续判定报错
df = pd.read_csv(args.input, dtype=str)

# ==========================================
# 2. 路径修复模块 (防止换电脑跑时报找不到图片的错)
# ==========================================
# 如果你在终端指定了 --img_root，它会把相对路径拼接成绝对路径
if args.img_root:
    def fix_path(x):
        if pd.isna(x) or str(x).strip() == '':
            return x
        s = str(x).strip()
        # 如果已经是绝对路径，就不管它
        if os.path.isabs(s) or s.startswith('/'):
            return s
        # 把 img_root 和原本的相对路径拼接在一起
        return os.path.normpath(os.path.join(args.img_root, s))
    
    # 假设第 0 列是图片路径，应用这个修复函数
    df.iloc[:, 0] = df.iloc[:, 0].apply(fix_path)


# ==========================================
# 3. 罕见病“保底”分配机制 (针对长尾分布)
# ==========================================
# 获取所有的标签列名（默认从第 3 列开始是疾病标签）
label_cols = df.columns[2:] if df.shape[1] > 2 else []

# 建立一个集合，用来存放那些被强行选中放入测试集的“天选”样本索引
seed_test_idx = set()

# 遍历每一个疾病标签
for label in label_cols:
    # 找到这个疾病标签为阳性 (值为 '1') 的所有数据所在的行索引
    pos_idx = df[df[label] == '1'].index.tolist()
    # 兼容性处理：如果没找到字符串 '1'，可能 Pandas 读成了数字 1，再找一次
    if not pos_idx:
        pos_idx = df[df[label] == 1].index.tolist()
        
    # 只要这个病在数据集里存在，就随机挑 1 个样本，强行塞入测试集
    if pos_idx:
        chosen = random.choice(pos_idx)
        seed_test_idx.add(chosen)

# 把被选中的这些“保底测试样本”单独提取出来，作为 seed_test_df
# drop_duplicates() 是为了防止某个样本同时患有多种罕见病，被多次选中
seed_test_df = df.loc[sorted(seed_test_idx)].drop_duplicates().reset_index(drop=True)

# 从总数据池中把这些已经拿走的样本删掉，剩下的用来做常规划分
remaining_df = df.drop(sorted(seed_test_idx)).reset_index(drop=True)


# ==========================================
# 4. 主体数据的严格数学划分 (Train / Val / Test)
# ==========================================
val_ratio = args.val_ratio
test_ratio = args.test_ratio
temp_ratio = val_ratio + test_ratio # 算一下一共需要留多少作为 非训练集 (默认 0.1 + 0.1 = 0.2)

if temp_ratio <= 0 or temp_ratio >= 1:
    raise ValueError("val_ratio + test_ratio must be between 0 and 1")

# 第一刀：把 remaining_df 按照 8:2 切开。
# train_df 占 80%，temp_df 占 20% (临时存着，准备再切)
train_df, temp_df = train_test_split(
    remaining_df, 
    test_size=temp_ratio, 
    random_state=args.seed, 
    shuffle=True
)

# 第二刀：把刚才的 temp_df (20%) 切成 val 和 extra_test
if len(temp_df) > 0:
    # 这里的数学逻辑极其精妙：想要从 20% 里切出一半(10%)给测试集
    # 比例就是 test_ratio(0.1) / temp_ratio(0.2) = 0.5
    val_df, extra_test_df = train_test_split(
        temp_df, 
        test_size=(test_ratio / temp_ratio), 
        random_state=args.seed, 
        shuffle=True
    )
else:
    # 极端情况防爆设计：如果没有剩余数据，给空表防报错
    val_df = pd.DataFrame(columns=df.columns)
    extra_test_df = pd.DataFrame(columns=df.columns)

# 把第一步“保底”拿出来的测试样本，和第二步常规切出来的测试样本拼在一起，就是最终的测试集！
test_df = pd.concat([seed_test_df, extra_test_df], ignore_index=True).drop_duplicates().reset_index(drop=True)


# ==========================================
# 5. 保存结果与数据泄露检查 (防作弊系统)
# ==========================================
os.makedirs(args.out_dir, exist_ok=True)

train_out = os.path.join(args.out_dir, 'skincap_50_train_set.csv')
val_out = os.path.join(args.out_dir, 'skincap_50_val_set.csv')
test_out = os.path.join(args.out_dir, 'skincap_50_test_set.csv')

# 写入硬盘
train_df.to_csv(train_out, index=False)
val_df.to_csv(val_out, index=False)
test_df.to_csv(test_out, index=False)

print("Wrote:", train_out, val_out, test_out)
print("Counts: train=%d, val=%d, test=%d" % (len(train_df), len(val_df), len(test_df)))

# 【极度重要】严格检查是否有数据泄露！
# 逻辑：利用集合(set)的交集(intersection)功能，看两张表的“图片路径”那一列是否有重复项。
def overlap(a,b):
    return len(set(a.iloc[:,0]).intersection(set(b.iloc[:,0])))

# 只有这里打印出 3 个 0，才说明你的数据划分是纯洁无瑕的，没有作弊！
print("overlaps train-val:", overlap(train_df, val_df))
print("overlaps train-test:", overlap(train_df, test_df))
print("overlaps val-test:", overlap(val_df, test_df))