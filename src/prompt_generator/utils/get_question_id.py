import os
import json


def get_question_id(question: str) -> str | None:
    json_path = "original-question-set.json"
    try:
        with open(json_path, "r") as f:
            question_set = json.load(f)

        for item in question_set:
            if item.get("question") == question:
                return str(item.get("question_id"))

        return None
    except FileNotFoundError:
        print("Warning: original-question-set.json not found")
        return None
    except Exception as e:
        print(f"Error reading question set: {e}")
        return None
