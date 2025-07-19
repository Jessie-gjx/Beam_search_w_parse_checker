import os
import json
from typing import Optional
from pydantic import BaseModel


class Question(BaseModel):
    question_id: int
    db_id: str
    question: str
    evidence: str
    SQL: str
    difficulty: str


def get_question(question_id: int) -> Optional[Question]:
    json_path = "original-question-set.json"
    try:
        with open(json_path, "r") as f:
            question_set = json.load(f)

        for question_data in question_set:
            if question_data.get("question_id") == question_id:
                return Question(**question_data)

        print(f"Warning: No question found with ID {question_id}")
        return None
    except FileNotFoundError:
        print("Warning: original-question-set.json not found")
        return None
    except Exception as e:
        print(f"Error reading question set: {e}")
        return None
