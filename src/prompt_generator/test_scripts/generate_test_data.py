import json
import random


def generate_test_set():
    input_file_path = "llm/data/mini_dev_sqlite.json"
    output_file_path = "llm/data/test_set_mini_dev.json"

    with open(input_file_path, "r") as f:
        data = json.load(f)

    random.seed(1029)
    random_sample = random.sample(data, 50)

    with open(output_file_path, "w") as f:
        json.dump(random_sample, f, indent=4)


if __name__ == "__main__":
    generate_test_set()
