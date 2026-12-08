from datasets import load_dataset as hf_load_dataset
from sklearn.model_selection import train_test_split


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


def load_data(dataset_name="defactify"):

    dataset_loaders = {
        "defactify": load_defactify,
        "hc3": load_hc3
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