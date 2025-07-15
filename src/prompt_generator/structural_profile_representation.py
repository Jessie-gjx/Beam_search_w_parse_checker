from typing import List, Dict

try:
    from typing import TypedDict
except ImportError:
    from typing_extensions import TypedDict
from src.prompt_generator.profiling import (
    TableWithProfiling,
    ColumnWithProfiling,
    ProfilingStats,
)
import re


class NLTableProfile(TypedDict):
    table_name: str
    columns: Dict[str, str]  # {column_name: column_description}


def generate_database_description(
    tables: List[TableWithProfiling],
) -> List[NLTableProfile]:
    """
    Generate structured column descriptions for database tables from profiling data.

    Args:
        tables: List of tables with profiling information

    Returns:
        List of table descriptions with column information
    """
    if not tables:
        return []

    result = []

    # Process each table
    for table in tables:
        table_description = _generate_table_description(table)
        result.append(table_description)

    return result


def _generate_table_description(table: TableWithProfiling) -> NLTableProfile:
    """Generate description for a single table."""
    table_name = table["table_name"]
    record_count = table["record_count"]
    columns = table["columns"]

    column_descriptions = {}

    # Process each column
    for column in columns:
        column_desc = _generate_column_description(column, record_count)
        column_descriptions[column["column_name"]] = column_desc

    return NLTableProfile(table_name=table_name, columns=column_descriptions)


def _generate_column_description(
    column: ColumnWithProfiling, total_records: int
) -> str:
    """Generate description for a single column."""
    name = column["column_name"]
    data_type = column["data_type"]
    is_pk = column["is_primary_key"]
    fk_to = column["foreign_key_to"]
    stats = column["profiling_stats"]

    sentences = []

    # Column header with type and key info
    header_parts = [f"({data_type})"]
    if is_pk:
        header_parts.append("PRIMARY KEY")
    if fk_to:
        header_parts.append(f"references {fk_to}")

    sentences.append(" - ".join(header_parts) + ".")

    # Generate profiling sentences
    profiling_sentences = _generate_profiling_sentences(stats, total_records)
    sentences.extend(profiling_sentences)

    return column["column_name"] + " - " + " ".join(sentences)


def _generate_profiling_sentences(
    stats: ProfilingStats, total_records: int
) -> List[str]:
    """Generate profiling description sentences for a column."""
    sentences = []

    value_counts = stats["value_counts"]
    shape_analysis = stats["shape_analysis"]
    top_k_values = stats["top_k_values"]

    null_count = value_counts["null"]
    distinct_count = value_counts["distinct"]

    # NULL / non-NULL handling
    if null_count == 0:
        sentences.append("There are no NULL values in this column.")
    else:
        sentences.append(f"{null_count} NULL values out of {total_records} records.")

    # Distinct count handling
    if distinct_count == total_records - null_count:
        sentences.append("All values are unique.")
    else:
        # Check for boolean-like behavior
        if distinct_count <= 2 and distinct_count > 0:
            unique_values = [
                str(item["value"])
                for item in top_k_values[:distinct_count]
                if item["value"] is not None
            ]
            sentences.append(
                f"This column behaves like a Boolean flag with values {{{', '.join(unique_values)}}}."
            )
        else:
            sentences.append(f"There are {distinct_count} distinct values.")

    # Min and max for ordered data
    min_val = shape_analysis["min_value"]
    max_val = shape_analysis["max_value"]
    if min_val is not None and max_val is not None and min_val != max_val:
        if _is_ordered_data(min_val, max_val, shape_analysis["char_profile"]):
            # Check for date patterns
            if _is_date_like(str(min_val)) and _is_date_like(str(max_val)):
                sentences.append(f"Date values range from '{min_val}' to '{max_val}'.")
            else:
                sentences.append(f"Values range from '{min_val}' to '{max_val}'.")

    # Top-k values
    top_k_sentence = _generate_top_k_sentence(
        top_k_values, distinct_count, total_records
    )
    if top_k_sentence:
        sentences.append(top_k_sentence)

    # Length analysis for text-like data
    length_sentence = _generate_length_sentence(shape_analysis, top_k_values)
    if length_sentence:
        sentences.append(length_sentence)

    # Character composition
    composition_sentence = _generate_composition_sentence(
        shape_analysis["char_profile"]
    )
    if composition_sentence:
        sentences.append(composition_sentence)

    # Common prefixes
    prefix_sentence = _generate_prefix_sentence(
        shape_analysis["common_prefixes"], total_records
    )
    if prefix_sentence:
        sentences.append(prefix_sentence)

    return sentences


def _is_ordered_data(min_val, max_val, char_profile) -> bool:
    """Check if data should be treated as ordered (numbers, dates, or lexicographic strings)."""
    # Try to parse as numbers
    try:
        float(str(min_val))
        float(str(max_val))
        return True
    except (ValueError, TypeError):
        pass

    # Check for date patterns
    if _is_date_like(str(min_val)) and _is_date_like(str(max_val)):
        return True

    # For strings, only show range if they seem meaningful (not just random text)
    min_str, max_str = str(min_val), str(max_val)
    if len(min_str) == len(max_str) and len(min_str) <= 10:
        return True

    return False


def _is_date_like(value_str: str) -> bool:
    """Check if a string looks like an ISO-8601 date."""
    return bool(re.match(r"^\d{4}-\d{2}-\d{2}", value_str))


def _generate_top_k_sentence(
    top_k_values: List, distinct_count: int, total_records: int
) -> str:
    """Generate sentence about top-k values."""
    if not top_k_values:
        return ""

    # Always show for small distinct counts
    if distinct_count <= 10:
        non_null_values = [
            str(item["value"]) for item in top_k_values if item["value"] is not None
        ]
        if non_null_values:
            display_values = non_null_values[:10]  # Cap at 10 for readability
            return f"Values include {', '.join(display_values)}."

    # Show for categorical-like columns (low cardinality relative to total)
    elif distinct_count > 0 and (distinct_count / total_records) < 0.2:
        non_null_values = [
            str(item["value"]) for item in top_k_values if item["value"] is not None
        ]
        if non_null_values:
            display_values = non_null_values[:5]  # Show fewer for high-cardinality
            return f"Common values include {', '.join(display_values)}."

    return ""


def _generate_length_sentence(shape_analysis, top_k_values) -> str:
    """Generate sentence about text length patterns."""
    if not top_k_values or not shape_analysis:
        return ""

    # Get some sample values to analyze
    sample_values = [
        str(item["value"]) for item in top_k_values[:5] if item["value"] is not None
    ]
    if not sample_values:
        return ""

    # Check if all samples have the same length
    lengths = [len(val) for val in sample_values]
    if len(set(lengths)) == 1 and lengths[0] > 0:
        length = lengths[0]
        return f"Values are always {length} characters long."

    # Check if this seems like text data
    avg_length = shape_analysis.get("avg_length", 0)
    if avg_length > 3 and _seems_text_like(sample_values):
        min_len = min(lengths) if lengths else 0
        max_len = max(lengths) if lengths else 0
        if min_len != max_len:
            return f"Lengths range from {min_len} to {max_len} characters (avg {avg_length:.1f})."

    return ""


def _seems_text_like(sample_values: List[str]) -> bool:
    """Check if values seem like text rather than pure numbers/codes."""
    if not sample_values:
        return False

    # If any value contains spaces or common text patterns, treat as text
    for val in sample_values:
        if " " in val or len(val) > 15:
            return True

    return False


def _generate_composition_sentence(char_profile) -> str:
    """Generate sentence about character composition."""
    has_upper = char_profile.get("has_uppercase", False)
    has_lower = char_profile.get("has_lowercase", False)
    has_digits = char_profile.get("has_digits", False)
    has_punct = char_profile.get("has_punctuation", False)

    # Count character type categories
    categories = []
    if has_upper or has_lower:
        categories.append("letters")
    if has_digits:
        categories.append("digits")
    if has_punct:
        categories.append("punctuation")

    # Only emit if the mix is informative
    if len(categories) == 1:
        if "digits" in categories:
            return "Every value is numeric."
        elif "letters" in categories:
            return "Every value contains only letters."
    elif len(categories) == 2 and "letters" in categories and "digits" in categories:
        return "Values contain letters and digits."

    return ""


def _generate_prefix_sentence(common_prefixes: List[str], total_records: int) -> str:
    """Generate sentence about common prefixes."""
    if len(common_prefixes) < 2:
        return ""

    # For now, just mention the top prefixes if we have multiple
    if len(common_prefixes) >= 2:
        top_prefixes = common_prefixes[:3]  # Show up to 3 prefixes
        prefix_list = "', '".join(top_prefixes)
        return f"Common prefixes include '{prefix_list}'."

    return ""
