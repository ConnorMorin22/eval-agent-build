import phoenix as px
import os
from dotenv import load_dotenv
from phoenix.otel import register
from openinference.instrumentation.openai import OpenAIInstrumentor
from openinference.semconv.trace import SpanAttributes
from opentelemetry.trace import Status, StatusCode
from openinference.instrumentation import TracerProvider

load_dotenv()

END_POINT=os.getenv("PHOENIX_COLLECTOR_ENDPOINT")

trace_provider = register(
    project_name="eval-api",
)

OpenAIInstrumentor().instrument(trace_provider=trace_provider)

tracer = trace_provider.get_tracer(__name__)