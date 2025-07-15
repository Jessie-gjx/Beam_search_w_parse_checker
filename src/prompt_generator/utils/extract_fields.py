from typing import List, Dict, Set, Tuple, Any

try:
    from typing import TypedDict
except ImportError:
    from typing_extensions import TypedDict
import sqlglot
from sqlglot import exp


class TableFieldMapping(TypedDict):
    """Dictionary type for table-field mappings"""

    table_name: str
    relevant_columns: List[str]


def _extract_tables_and_columns_sqlglot(sql_query: str) -> Dict[str, Any]:
    """
    Extract tables and columns from an SQL query using SQLGlot.

    Args:
        sql_query (str): The SQL query to parse

    Returns:
        Dict[str, Any]: Dictionary with 'tables', 'columns', and 'table_columns' keys
    """
    result = {"tables": set(), "columns": set(), "table_columns": {}}  # table_name -> set of columns

    # Parse the SQL query using SQLGlot with MySQL dialect to handle backticks
    try:
        parsed = sqlglot.parse_one(sql_query, dialect="mysql")
    except Exception:
        # If MySQL dialect fails, try with standard SQL
        parsed = sqlglot.parse_one(sql_query)

    # Get all subquery aliases and their computed fields to avoid treating them as real table columns
    subquery_aliases = set()
    subquery_computed_fields = {}  # subquery_alias -> set of computed field names

    for subquery in parsed.find_all(exp.Subquery):
        if subquery.alias:
            subquery_aliases.add(subquery.alias)
            # Get the computed fields (aliases) from the subquery's SELECT
            computed_fields = set()
            for select in subquery.find_all(exp.Select):
                for expression in select.expressions:
                    if hasattr(expression, "alias") and expression.alias:
                        computed_fields.add(expression.alias)
            subquery_computed_fields[subquery.alias] = computed_fields

    # Get all tables (but exclude subquery aliases)
    for table in parsed.find_all(exp.Table):
        table_name = table.name
        # Only add if it's not a subquery alias
        if table_name not in subquery_aliases:
            result["tables"].add(table_name)
            if table_name not in result["table_columns"]:
                result["table_columns"][table_name] = set()

    # Handle CTEs (Common Table Expressions) specially
    for cte in parsed.find_all(exp.CTE):
        # Get the source table(s) in the CTE
        cte_tables = []
        for table in cte.find_all(exp.Table):
            cte_tables.append(table.name)

        # Get columns in the CTE's SELECT
        for select in cte.find_all(exp.Select):
            for column in select.find_all(exp.Column):
                column_name = column.name
                result["columns"].add(column_name)

                # If column has explicit table reference, use it
                if column.table:
                    table_name = column.table
                    actual_table_name = _resolve_table_name(parsed, table_name)
                    if actual_table_name:
                        if actual_table_name not in result["table_columns"]:
                            result["table_columns"][actual_table_name] = set()
                        result["table_columns"][actual_table_name].add(column_name)
                else:
                    # For columns without explicit table reference in CTE context,
                    # associate them with the source table(s) in the CTE
                    for table_name in cte_tables:
                        if table_name not in result["table_columns"]:
                            result["table_columns"][table_name] = set()
                        result["table_columns"][table_name].add(column_name)

    # Get all columns (for non-CTE contexts)
    for column in parsed.find_all(exp.Column):
        column_name = column.name
        result["columns"].add(column_name)

        # Try to get the table name
        if column.table:
            table_name = column.table

            # Check if this is a reference to a computed field in a subquery
            if table_name in subquery_aliases and column_name in subquery_computed_fields.get(table_name, set()):
                # This is a computed field reference - don't treat it as a real table column
                # Instead, process the subquery to find the actual source columns
                continue

            # Resolve any aliases to actual table names
            actual_table_name = _resolve_table_name(parsed, table_name)
            if actual_table_name:
                if actual_table_name not in result["table_columns"]:
                    result["table_columns"][actual_table_name] = set()
                result["table_columns"][actual_table_name].add(column_name)

    # Handle subqueries - find columns that don't have explicit table references
    # but appear in the same SELECT/WHERE context as tables
    for subquery in parsed.find_all(exp.Subquery):
        subquery_tables = []
        for table in subquery.find_all(exp.Table):
            subquery_tables.append(table.name)

        # Find columns in this subquery that don't have table references
        for column in subquery.find_all(exp.Column):
            column_name = column.name
            result["columns"].add(column_name)

            if column.table:
                table_name = column.table
                actual_table_name = _resolve_table_name(parsed, table_name)
                if actual_table_name:
                    if actual_table_name not in result["table_columns"]:
                        result["table_columns"][actual_table_name] = set()
                    result["table_columns"][actual_table_name].add(column_name)
            else:
                # For columns without explicit table reference in subquery context,
                # associate them with the source table(s) in the subquery
                for table_name in subquery_tables:
                    if table_name not in result["table_columns"]:
                        result["table_columns"][table_name] = set()
                    result["table_columns"][table_name].add(column_name)

    # Also check for columns in function calls
    for func in parsed.find_all(exp.Anonymous):  # Anonymous functions like COUNT
        for column in func.find_all(exp.Column):
            column_name = column.name
            result["columns"].add(column_name)

            if column.table:
                table_name = column.table

                # Check if this is a reference to a computed field in a subquery
                if table_name in subquery_aliases and column_name in subquery_computed_fields.get(table_name, set()):
                    # This is a computed field reference - don't treat it as a real table column
                    continue

                actual_table_name = _resolve_table_name(parsed, table_name)
                if actual_table_name:
                    if actual_table_name not in result["table_columns"]:
                        result["table_columns"][actual_table_name] = set()
                    result["table_columns"][actual_table_name].add(column_name)

    # Handle built-in functions like COUNT, SUM, etc.
    for func in parsed.find_all(exp.Count, exp.Sum, exp.Avg, exp.Min, exp.Max):
        for column in func.find_all(exp.Column):
            column_name = column.name
            result["columns"].add(column_name)

            if column.table:
                table_name = column.table

                # Check if this is a reference to a computed field in a subquery
                if table_name in subquery_aliases and column_name in subquery_computed_fields.get(table_name, set()):
                    # This is a computed field reference - don't treat it as a real table column
                    continue

                actual_table_name = _resolve_table_name(parsed, table_name)
                if actual_table_name:
                    if actual_table_name not in result["table_columns"]:
                        result["table_columns"][actual_table_name] = set()
                    result["table_columns"][actual_table_name].add(column_name)

    return result


def _resolve_table_name(parsed_query, table_reference: str) -> str:
    """Resolve table alias to actual table name, including subquery aliases"""
    try:
        # First, check if it's a subquery alias
        for subquery in parsed_query.find_all(exp.Subquery):
            if subquery.alias == table_reference:
                # Find the actual table(s) inside the subquery
                tables_in_subquery = []
                for table in subquery.find_all(exp.Table):
                    tables_in_subquery.append(table.name)

                # If there's only one table in the subquery, return it
                if len(tables_in_subquery) == 1:
                    return tables_in_subquery[0]
                # If multiple tables, we'll return the first one (could be improved)
                elif len(tables_in_subquery) > 1:
                    return tables_in_subquery[0]

        # Then check for regular table aliases
        for table in parsed_query.find_all(exp.Table):
            if hasattr(table, "alias") and table.alias == table_reference:
                return table.name

        # If no alias found, return the reference as-is (it might be the actual table name)
        return table_reference
    except:
        return table_reference


def extract_schema_elements(sql_query: str) -> List[TableFieldMapping]:
    """
    Extract schema elements from SQL query using SQLGlot and return as list of table-field mappings.

    Args:
        sql_query (str): The SQL query to parse

    Returns:
        List[TableFieldMapping]: List of table-field mappings showing which columns are used from each table
    """
    try:
        # Try to clean the SQL query for better parsing
        cleaned_sql = sql_query.replace("`", '"')  # Replace backticks with double quotes

        # First try with cleaned SQL
        try:
            extracted = _extract_tables_and_columns_sqlglot(cleaned_sql)
        except Exception:
            # If cleaning fails, try original SQL
            extracted = _extract_tables_and_columns_sqlglot(sql_query)

        # Create table-field mappings
        table_field_mappings = []

        # Add tables that have columns mapped to them
        for table_name, columns in extracted["table_columns"].items():
            if columns:  # Only include tables that have columns
                table_field_mappings.append({"table_name": table_name, "relevant_columns": sorted(list(columns))})

        # Add tables that don't have explicit column mappings but are referenced
        for table_name in extracted["tables"]:
            # Check if this table is already in our mappings
            if not any(mapping["table_name"] == table_name for mapping in table_field_mappings):
                table_field_mappings.append({"table_name": table_name, "relevant_columns": []})

        return table_field_mappings

    except Exception as e:
        # If parsing fails completely, return empty list
        print(f"Warning: Failed to parse SQL query: {str(e)}")
        return []
