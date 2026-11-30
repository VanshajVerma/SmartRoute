"""Offline routing and completion with the bundled mock configuration."""

from smartroute import SmartRouter

router = SmartRouter.from_config("configs/example.yaml")
messages = [{"role": "user", "content": "Explain binary search."}]

decision = router.route(messages)
print(f"Dry-run: {decision.selected_model} ({decision.reason})")

response = router.completion(messages)
print(f"Mock response: {response.content}")
