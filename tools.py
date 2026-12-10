import re
from pathlib import Path
import pandas as pd
import json
import duckdb
from pydantic import BaseModel, Field
from config import client, MODEL
from eval.tracing import tracer

# Database lookup tool

TRANSACTION_DATA_FILE_PATH = Path(__file__).parent / "data" / "2024-10-09T02_18_39.559Z-transactions.csv"

SQL_GENERATION_PROMPT = """
Generate an SQL query based on a prompt. Do not reply with anything else besides the SQL query.
The prompt is: {prompt}

The table name is: {table_name}
The available columns (name: type) are:
{columns}
Use these column names exactly as written. This is DuckDB SQL.

"""
@tracer.chain()
def generate_sql_query(prompt: str, columns: list, table_name: str) -> str:
    formatted_prompt = SQL_GENERATION_PROMPT.format(
        prompt=prompt,
        columns=columns,
        table_name=table_name
    )
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": formatted_prompt}], 
    )

    return response.choices[0].message.content

@tracer.chain()
def load_transactions() -> pd.DataFrame:
    df = pd.read_csv(TRANSACTION_DATA_FILE_PATH, parse_dates=["Date", "Original Date"])
    # "Account Type" -> "account_type" so generated SQL doesn't need quoted identifiers
    df.columns = [re.sub(r"\W+", "_", c).strip("_").lower() for c in df.columns]
    return df

@tracer.tool()
def lookup_sales_data(prompt: str) -> str:
    sql_query = None
    try:
        table_name = "sales"

        df = load_transactions()
        duckdb.sql(f"CREATE OR REPLACE TABLE {table_name} AS SELECT * FROM df")

        columns = "\n".join(f"- {c}: {t}" for c, t in df.dtypes.astype(str).items())
        sql_query = generate_sql_query(prompt, columns, table_name)
        sql_query = sql_query.strip()
        sql_query = sql_query.replace("```sql", "").replace("```", "")

        result = duckdb.sql(sql_query).df()

        if result.empty:
            return f"The query returned no rows.\nSQL: {sql_query}"
        return result.to_string()
    except Exception as e:
        return f"Error occurred: {e}\nSQL: {sql_query}"
    

# DATA ANALYSIS TOOL

DATA_ANALYSIS_PROMPT = """
Analyze the following data: {data}
Your job is to answer the following question: {question}
"""
@tracer.tool()
def analyze_sales_data(prompt: str, data: str) -> str:
    formatted_prompt = DATA_ANALYSIS_PROMPT.format(
        data=data,
        question=prompt
    )

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": formatted_prompt}],
    )

    analysis = response.choices[0].message.content

    return analysis if analysis else "No analysis could be generated."

# DATA_VISUALIZATION_TOOL

class VisualizationConfig(BaseModel):
    chart_type: str = Field(..., description="Type of chart to generate")
    x_axis: str = Field(..., description="Name of the x-axis column")
    y_axis: str = Field(..., description="Name of the y-axis column")
    title: str = Field(..., description="Title of the chart")

CHART_GENERATION_PROMPT = """
Generate a chart configuration based on this data: {data}
The goal is to show: {visualization_goal}
"""

@tracer.chain()
def extract_chart_config(data: str, visualization_goal: str) -> dict:
    formatted_prompt = CHART_GENERATION_PROMPT.format(
        data=data,
        visualization_goal=visualization_goal
    )

    try:
        response = client.chat.completions.parse(
            model=MODEL,
            messages=[{"role": "user", "content": formatted_prompt}],
            response_format=VisualizationConfig,
        )
        chart_config = response.choices[0].message.parsed
        return {
            "chart_type": chart_config.chart_type,
            "x_axis": chart_config.x_axis,
            "y_axis": chart_config.y_axis,
            "title": chart_config.title,
            "data": data
        }
    except Exception:
        return {
            "chart_type": "line", 
            "x_axis": "date",
            "y_axis": "value",
            "title": visualization_goal,
            "data": data
        }
    
CREATE_CHART_PROMPT = """
Write python code to create a chart based on the following configuration.
Only return the code, no other text.
config: {config}
"""

@tracer.chain()
def create_chart(config: dict) -> str:
    formatted_prompt = CREATE_CHART_PROMPT.format(config=config)

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": formatted_prompt}],
    )

    code = response.choices[0].message.content
    code = code.replace("```python", "").replace("```", "")
    code = code.strip()
    
    return code

@tracer.tool()
def generate_visualization(data: str, visualization_goal: str) -> str:
    """Generate a visualization based on the data and goal"""
    config = extract_chart_config(data, visualization_goal)
    code = create_chart(config)
    return code
