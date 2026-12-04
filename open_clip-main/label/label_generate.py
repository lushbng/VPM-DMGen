import json
import pandas as pd
import os

# 拼接前缀
prefix = "data/HumanArt/"

# 处理训练集
with open("data/HumanArt/mapping_file_training.json", "r") as f:
    data = json.load(f)

train_df = {"filepath": [], "title": []}
for key, value in data.items():
    train_df["filepath"].append(os.path.join(prefix, value["img_path"]))
    train_df["title"].append(value["prompt"])

df = pd.DataFrame.from_dict(train_df)
df.to_csv(os.path.join("label", "train_data.csv"), index=False, sep="\t")

# 处理验证集
with open("data/HumanArt/mapping_file_validation.json", "r") as f:
    data = json.load(f)

val_df = {"filepath": [], "title": []}
for key, value in data.items():
    val_df["filepath"].append(os.path.join(prefix, value["img_path"]))
    val_df["title"].append(value["prompt"])

df = pd.DataFrame.from_dict(val_df)
df.to_csv(os.path.join("label", "val_data.csv"), index=False, sep="\t")
