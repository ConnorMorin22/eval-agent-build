from config import client, MODEL
from router import tools, handle_tool_calls
from eval.tracing import tracer
from opentelemetry.trace import StatusCode

SYSTEM_PROMPT = """
You are a helpful assistant that can answer questions about the Store Sales on items from 2024.
"""


def run_agent(messages):
    print("Running agent with messages:", messages)

    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]

    if not any(
        isinstance(message, dict) and message.get("role") == "system" for message in messages
    ):
        system_prompt = {"role": "system", "content": SYSTEM_PROMPT}
        messages.insert(0, system_prompt)

    while True:

        print("Starting router call span")
        with tracer.start_as_current_span(
            "router_call", openinference_span_kind="chain",
        ) as span:
            span.set_input(value=messages)
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=tools,
            )
        messages.append(response.choices[0].message.model_dump())
        tool_calls = response.choices[0].message.tool_calls
        print("Received response with tool calls:", bool(tool_calls))
        span.set_status(StatusCode.OK)

        if tool_calls:
            print("Processing tool calls:", tool_calls)
            messages = handle_tool_calls(tool_calls, messages)
            span.set_output(value=tool_calls)
        else:
            print("No tool calls, returning final response\n")
            span.set_output(value=response.choices[0].message.content)            
            return response.choices[0].message.content

def start_main_span(messages):
    print("Starting main span with messages:", messages)

    with tracer.start_as_current_span(
        "Agent Run", openinference_span_kind="agent"
    ) as span:
        span.set_input(value=messages)
        ret = run_agent(messages)
        print("Main span completed with return value:", ret)
        span.set_output(value=ret)
        span.set_status(StatusCode.OK)
        return ret