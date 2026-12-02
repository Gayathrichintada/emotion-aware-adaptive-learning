
from datasets import load_dataset

dataset = load_dataset("dair-ai/emotion")

for split_name, split_data in dataset.items():
    split_data.to_csv(f"dair_{split_name}.csv")
    print(split_name, len(split_data))

print("Dataset downloaded successfully!")