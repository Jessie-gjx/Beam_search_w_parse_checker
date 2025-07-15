import sqlite3
import random
import sys
import json
import os
from pathlib import Path
from typing import List, Any, Dict, Tuple, Optional

from src.prompt_generator.utils.get_connection import get_connection

try:
    from typing import TypedDict
except ImportError:
    from typing_extensions import TypedDict
from src.prompt_generator.schema_retriever import DatabaseSchema


class ValueCounts(TypedDict):
    null: int
    non_null: int
    distinct: int


class CharProfile(TypedDict):
    has_uppercase: bool
    has_lowercase: bool
    has_digits: bool
    has_punctuation: bool


class ShapeAnalysis(TypedDict):
    min_value: Any
    max_value: Any
    avg_length: float
    char_profile: CharProfile
    common_prefixes: List[str]


class TopKValue(TypedDict):
    value: Any
    count: int


class ProfilingStats(TypedDict):
    value_counts: ValueCounts
    shape_analysis: ShapeAnalysis
    top_k_values: List[TopKValue]


class ColumnWithProfiling(TypedDict):
    column_name: str
    data_type: str
    is_primary_key: bool
    foreign_key_to: Optional[str]
    profiling_stats: ProfilingStats


class TableWithProfiling(TypedDict):
    table_name: str
    record_count: int
    columns: List[ColumnWithProfiling]


def profile_database(
    db_id: str, schema: DatabaseSchema, use_cache: bool = False
) -> List[TableWithProfiling]:
    """
    Profiles the database to gather statistics and augments the schema with this information.

    Args:
        db_path: Path to the SQLite database file
        schema: Database schema information
        use_cache: Whether to use cached profiling data if available (default: False)

    Returns:
        List of tables with profiling information
    """
    # Create cache directory if it doesn't exist
    cache_dir = Path("src/prompt_generator/cache/profile-info")
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Cache file path
    cache_file = cache_dir / f"{db_id}.json"

    # If using cache and cache file exists, load and return cached data
    if use_cache and cache_file.exists():
        try:
            with open(cache_file, "r") as f:
                cached_data = json.load(f)
            return cached_data
        except (json.JSONDecodeError, IOError) as e:
            print(f"Warning: Could not load cache file {cache_file}: {e}")
            # Continue with profiling if cache loading fails

    # Perform the profiling
    conn = get_connection(db_id)
    cursor = conn.cursor()

    augmented_tables: List[TableWithProfiling] = []

    for table in schema["tables"]:
        table_name = table["name"]

        # Get record count
        cursor.execute(f"SELECT COUNT(*) FROM `{table_name}`")
        record_count = cursor.fetchone()[0]

        augmented_columns: List[ColumnWithProfiling] = []
        for column in table["columns"]:
            column_name = column["name"]

            # Value Counts
            cursor.execute(
                f"SELECT COUNT(*) FROM `{table_name}` WHERE `{column_name}` IS NULL"
            )
            null_count = cursor.fetchone()[0]
            non_null_count = record_count - null_count
            cursor.execute(
                f"SELECT COUNT(DISTINCT `{column_name}`) FROM `{table_name}`"
            )
            distinct_count = cursor.fetchone()[0]

            value_counts = ValueCounts(
                null=null_count, non_null=non_null_count, distinct=distinct_count
            )

            # Shape Analysis
            # Combined Shape Analysis Query
            combined_shape_query = f"""
            SELECT
              MIN(`{column_name}`),
              MAX(`{column_name}`),
              AVG(LENGTH(`{column_name}`)),
              MAX(CASE WHEN `{column_name}` GLOB '*[A-Z]*' THEN 1 ELSE 0 END),
              MAX(CASE WHEN `{column_name}` GLOB '*[a-z]*' THEN 1 ELSE 0 END),
              MAX(CASE WHEN `{column_name}` GLOB '*[0-9]*' THEN 1 ELSE 0 END),
              MAX(CASE WHEN `{column_name}` NOT GLOB '[a-zA-Z0-9]*' THEN 1 ELSE 0 END)
            FROM `{table_name}`
            WHERE `{column_name}` IS NOT NULL;
            """
            cursor.execute(combined_shape_query)
            (
                min_val,
                max_val,
                avg_len,
                has_uppercase,
                has_lowercase,
                has_digits,
                has_punctuation,
            ) = cursor.fetchone()

            common_prefixes_query = f"""
            SELECT SUBSTR(`{column_name}`, 1, 3) as prefix, COUNT(*) as num_occurrences
            FROM `{table_name}`
            WHERE `{column_name}` IS NOT NULL AND LENGTH(`{column_name}`) >= 3
            GROUP BY prefix
            ORDER BY num_occurrences DESC
            LIMIT 5;
            """
            cursor.execute(common_prefixes_query)
            common_prefixes = [row[0] for row in cursor.fetchall()]

            shape_analysis = ShapeAnalysis(
                min_value=min_val,
                max_value=max_val,
                avg_length=avg_len if avg_len is not None else 0,
                char_profile=CharProfile(
                    has_uppercase=bool(has_uppercase),
                    has_lowercase=bool(has_lowercase),
                    has_digits=bool(has_digits),
                    has_punctuation=bool(has_punctuation),
                ),
                common_prefixes=common_prefixes,
            )

            # Top-K Values
            cursor.execute(
                f"SELECT `{column_name}`, COUNT(*) as c FROM `{table_name}` GROUP BY `{column_name}` ORDER BY c DESC LIMIT 5"
            )
            top_k_values = [
                TopKValue(value=row[0], count=row[1]) for row in cursor.fetchall()
            ]

            profiling_stats = ProfilingStats(
                value_counts=value_counts,
                shape_analysis=shape_analysis,
                top_k_values=top_k_values,
            )

            foreign_key_to = None
            for fk in table["foreign_keys"]:
                if fk["from_column"] == column_name:
                    foreign_key_to = f"{fk['to_table']}.{fk['to_column']}"
                    break

            augmented_columns.append(
                ColumnWithProfiling(
                    column_name=column["name"],
                    data_type=column["type"],
                    is_primary_key=column["primary_key"],
                    foreign_key_to=foreign_key_to,
                    profiling_stats=profiling_stats,
                )
            )

        augmented_tables.append(
            TableWithProfiling(
                table_name=table_name,
                record_count=record_count,
                columns=augmented_columns,
            )
        )

    conn.close()

    with open(cache_file, "w") as f:
        json.dump(augmented_tables, f, indent=2, default=str)

    return augmented_tables
