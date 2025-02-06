broker_url = "redis://localhost:6379/0"  # Use Redis as the broker
result_backend = "redis://localhost:6379/0"  # Store results in Redis
task_serializer = "json"
accept_content = ["json"]
