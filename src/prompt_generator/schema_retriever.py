import sqlite3
from typing import List

from src.prompt_generator.utils.get_connection import get_connection

try:
    from typing import TypedDict
except ImportError:
    from typing_extensions import TypedDict


# Type definitions for schema structure
class Column(TypedDict):
    name: str
    type: str
    nullable: bool
    primary_key: bool


class ForeignKey(TypedDict):
    from_column: str
    to_table: str
    to_column: str


class Table(TypedDict):
    name: str
    columns: List[Column]
    foreign_keys: List[ForeignKey]


class DatabaseSchema(TypedDict):
    database_name: str
    tables: List[Table]


class TestQuestion(TypedDict):
    question_id: int
    db_id: str
    question: str
    evidence: str
    SQL: str
    difficulty: str


def retrieve_schema(db_id: str) -> DatabaseSchema:
    print("retrieving schema for db_id: ", db_id)
    conn = get_connection(db_id)
    cursor = conn.cursor()

    # Get table names
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = [row[0] for row in cursor.fetchall()]

    schema: DatabaseSchema = {"database_name": db_id, "tables": []}

    for table_name in tables:
        if table_name == "sqlite_sequence":
            continue

        # Get table info
        cursor.execute(f"PRAGMA table_info(`{table_name}`);")
        columns_info = cursor.fetchall()

        columns: List[Column] = []
        for col in columns_info:
            columns.append(
                {
                    "name": col[1],
                    "type": col[2],
                    "nullable": col[3] == 0,
                    "primary_key": col[5] > 0,
                }
            )

        # Get foreign keys
        cursor.execute(f"PRAGMA foreign_key_list(`{table_name}`);")
        fks_info = cursor.fetchall()

        foreign_keys: List[ForeignKey] = []
        for fk in fks_info:
            foreign_keys.append(
                {"from_column": fk[3], "to_table": fk[2], "to_column": fk[4]}
            )

        schema["tables"].append(
            {"name": table_name, "columns": columns, "foreign_keys": foreign_keys}
        )

    conn.close()
    return schema
