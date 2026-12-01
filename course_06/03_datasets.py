# Video 6 - Part 3: the datasets library
# Beans: photos of bean leaves, 3 classes (2 diseases + healthy)
import matplotlib.pyplot as plt
from datasets import load_dataset

ds = load_dataset("AI-Lab-Makerere/beans")  # downloads once, then uses the local cache
print(ds)                                   # splits: train / validation / test
print(ds["train"].features)                 # column names and types

labels = ds["train"].features["labels"].names
print("Classes:", labels)

example = ds["train"][0]                    # one row = a Python dict
print(example["labels"], labels[example["labels"]])

# Show a few images
for i in range(4):
    row = ds["train"][i * 250]
    plt.subplot(1, 4, i + 1)
    plt.imshow(row["image"])                # already a PIL image
    plt.title(labels[row["labels"]], fontsize=8)
    plt.axis("off")
plt.savefig("beans.png")

# Useful operations
small = ds["train"].shuffle(seed=0).select(range(100))   # random 100 rows
healthy = ds["train"].filter(lambda row: row["labels"] == 2)
print("Healthy leaves in train:", len(healthy))
