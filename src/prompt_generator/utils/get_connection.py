import sqlite3


def get_connection(db_id: str) -> sqlite3.Connection:
    return sqlite3.connect(f"databases/{db_id}.sqlite")
