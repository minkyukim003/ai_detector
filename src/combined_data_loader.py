from datasets import load_dataset as hf_load_dataset
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils import shuffle
import numpy as np


DATASET_CONFIGS = {
    "defactify": {
        "source": "Rajarshi-Roy-research/Defactify_Text_Dataset",
        "text_column": "Text",
        "label_column": "Label_A",
        "label_mapping": {
            0: "Human",
            1: "AI"
        }
    },

    "hc3": {
        "source": "Hello-SimpleAI/HC3",
        "config": "default",
        "human_column": "human_answers",
        "ai_column": "chatgpt_answers",
        "label_mapping": {
            0: "Human",
            1: "AI"
        }
    },

    "raid": {
        "source": "liamdugan/raid",
        "config": "raid",
        "text_column": "generation",
        "label_column": "model",
        "group_column": "source_id",
        "samples_per_class": 25000,
        "shuffle_buffer": 100000,
        "label_mapping": {
            0: "Human",
            1: "AI"
        }
    }
}

def clean_text_data(texts, labels):
    if len(texts) != len(labels):
        raise ValueError(
            f"Text and label counts do not match: "
            f"{len(texts)} texts, {len(labels)} labels"
        )

    cleaned_texts = []
    cleaned_labels = []

    removed = 0

    for text, label in zip(texts, labels):

        if not isinstance(text, str) or not text.strip():
            removed += 1
            continue

        cleaned_texts.append(text.strip())
        cleaned_labels.append(label)

    print(f"Removed invalid examples: {removed}")

    return cleaned_texts, cleaned_labels


def load_defactify():

    config = DATASET_CONFIGS["defactify"]

    dataset = hf_load_dataset(config["source"])

    data = {}

    for split in ["train", "validation", "test"]:

        texts = dataset[split][config["text_column"]]
        labels = dataset[split][config["label_column"]]

        texts, labels = clean_text_data(texts, labels)

        data[split] = {
            "texts": texts,
            "labels": labels
        }

    return {
        "data": data,
        "label_mapping": config["label_mapping"]
    }


def load_hc3():

    config = DATASET_CONFIGS["hc3"]

    print("Downloading HC3 dataset...")

    dataset = hf_load_dataset(
        config["source"],
        config["config"],
        revision="refs/convert/parquet"
    )

    # HC3 contains one row per question.
    # Each row can contain multiple human and ChatGPT answers.

    texts = []
    labels = []

    for example in dataset["train"]:
        # Extract human answers (label 0)
        for answer in example[config["human_column"]] or []:

            if isinstance(answer, str) and answer.strip():
                texts.append(answer.strip())
                labels.append(0)

        # Extract ChatGPT answers (label 1)
        for answer in example[config["ai_column"]] or []:

            if isinstance(answer, str) and answer.strip():
                texts.append(answer.strip())
                labels.append(1)

    print(f"Total HC3 examples: {len(texts)}")

    texts, labels = clean_text_data(texts, labels)

    # First split: 80% training, 20% temporary
    X_train, X_temp, y_train, y_temp = train_test_split(
        texts,
        labels,
        test_size=0.20,
        random_state=42,
        stratify=labels
    )

    # Second split: 10% validation, 10% test
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp
    )

    data = {
        "train": {
            "texts": X_train,
            "labels": y_train
        },

        "validation": {
            "texts": X_val,
            "labels": y_val
        },

        "test": {
            "texts": X_test,
            "labels": y_test
        }
    }

    return {
        "data": data,
        "label_mapping": config["label_mapping"]
    }

def load_raid():

    config = DATASET_CONFIGS["raid"]

    print("Loading RAID dataset in streaming mode...")

    dataset = hf_load_dataset(
        config["source"],
        config["config"],
        split="train",
        streaming=True
    )

    # Shuffle the stream to obtain a more representative subset.
    dataset = dataset.shuffle(
        seed=42,
        buffer_size=config["shuffle_buffer"]
    )

    texts = []
    labels = []
    groups = []

    class_counts = {
        0: 0,
        1: 0
    }

    samples_per_class = config["samples_per_class"]

    print("Sampling RAID examples...")

    for example in dataset:

        text = example.get(config["text_column"])
        model_name = example.get(config["label_column"])
        source_id = example.get(config["group_column"])

        if not isinstance(text, str) or not text.strip():
            continue

        if not isinstance(model_name, str):
            continue

        # Human = 0, AI = 1
        label = 0 if model_name.lower() == "human" else 1

        # Keep the sample balanced.
        if class_counts[label] >= samples_per_class:
            continue

        # Use source_id to prevent related samples
        # from appearing in different splits.
        if not source_id:
            source_id = example.get("id")

        if not source_id:
            continue

        texts.append(text.strip())
        labels.append(label)
        groups.append(str(source_id))

        class_counts[label] += 1

        if all(
            count >= samples_per_class
            for count in class_counts.values()
        ):
            break

    if min(class_counts.values()) < samples_per_class:
        raise ValueError(
            f"Could not collect enough RAID examples. "
            f"Collected: {class_counts}"
        )

    print("\nRAID sampling complete.")
    print("Total examples:", len(texts))
    print("Human:", class_counts[0])
    print("AI:", class_counts[1])

    return texts, labels, groups


def split_raid_data(texts, labels, groups):

    X = np.asarray(texts, dtype=object)
    y = np.asarray(labels)
    groups = np.asarray(groups)

    # ==========================================
    # 1. Create training/validation and test
    # ==========================================

    splitter = StratifiedGroupKFold(
        n_splits=10,
        shuffle=True,
        random_state=42
    )

    train_val_idx, test_idx = next(
        splitter.split(X, y, groups)
    )

    # ==========================================
    # 2. Create training and validation
    # ==========================================

    X_train_val = X[train_val_idx]
    y_train_val = y[train_val_idx]
    groups_train_val = groups[train_val_idx]

    splitter = StratifiedGroupKFold(
        n_splits=9,
        shuffle=True,
        random_state=43
    )

    train_idx_rel, val_idx_rel = next(
        splitter.split(
            X_train_val,
            y_train_val,
            groups_train_val
        )
    )

    train_idx = train_val_idx[train_idx_rel]
    val_idx = train_val_idx[val_idx_rel]

    data = {
        "train": {
            "texts": X[train_idx].tolist(),
            "labels": y[train_idx].tolist()
        },

        "validation": {
            "texts": X[val_idx].tolist(),
            "labels": y[val_idx].tolist()
        },

        "test": {
            "texts": X[test_idx].tolist(),
            "labels": y[test_idx].tolist()
        }
    }

    return data

def load_defactify_raid():
    print("\nLoading Defactify + RAID...")

    # ==========================================
    # 1. Load Defactify
    # ==========================================

    defactify = load_defactify()

    defactify_data = defactify["data"]

    # ==========================================
    # 2. Load and split RAID
    # ==========================================

    raid_texts, raid_labels, raid_groups = load_raid()

    raid_data = split_raid_data(
        raid_texts,
        raid_labels,
        raid_groups
    )

    # ==========================================
    # 3. Combine corresponding splits
    # ==========================================

    combined_data = {}

    for split in ["train", "validation", "test"]:

        print(f"\nCombining {split} data...")

        combined_texts = (
            defactify_data[split]["texts"]
            + raid_data[split]["texts"]
        )

        combined_labels = (
            defactify_data[split]["labels"]
            + raid_data[split]["labels"]
        )

        # Shuffle the combined data.
        combined_texts, combined_labels = shuffle(
            combined_texts,
            combined_labels,
            random_state=42
        )

        combined_data[split] = {
            "texts": combined_texts,
            "labels": combined_labels
        }

    # ==========================================
    # 4. Print final dataset statistics
    # ==========================================

    print("\n========== Combined Dataset Statistics ==========")

    for split, split_data in combined_data.items():

        labels = split_data["labels"]

        print(f"\n{split.upper()}")
        print("Total:", len(labels))
        print("Human:", labels.count(0))
        print("AI:", labels.count(1))

    return {
        "data": combined_data,

        # Preserve original Defactify test split
        "defactify_test": defactify_data["test"],

        "label_mapping": {
            0: "Human",
            1: "AI"
        }
    }


def load_data(dataset_name="defactify"):
    dataset_loaders = {
        "defactify": load_defactify,
        "hc3": load_hc3,
        "defactify_raid": load_defactify_raid
    }

    if dataset_name not in dataset_loaders:

        raise ValueError(
            f"Unknown dataset: {dataset_name}. "
            f"Available datasets: {list(dataset_loaders.keys())}"
        )

    print(f"\nLoading dataset: {dataset_name}")

    return dataset_loaders[dataset_name]()


if __name__ == "__main__":

    dataset = load_data("hc3")

    print("\nDataset successfully loaded!")

    for split, split_data in dataset["data"].items():

        print(f"\n{split.upper()}")
        print("Examples:", len(split_data["texts"]))
        print("Labels:", len(split_data["labels"]))

        print("Human:", split_data["labels"].count(0))
        print("AI:", split_data["labels"].count(1))