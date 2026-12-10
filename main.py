from agent import start_main_span

results = start_main_span([{"role": "user", "content": "Where was my highest spend, and can you explain what it is?"}])

# run_agent returns the full message history; the last message is the model's final answer
print(results)
