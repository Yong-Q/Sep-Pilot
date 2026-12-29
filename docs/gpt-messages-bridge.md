# Local GPT Messages bridge

Use this optional adapter when a Python caller already speaks the Anthropic Messages protocol. The SDK connects to a fresh loopback port. Sep-Pilot's signed-in Codex CLI handles each model turn with `gpt-6.2-sol` and medium reasoning effort. The caller owns the conversation history, tool authorizations and execution. The existing provider and the main application's routing remain unchanged.

## Use

Run this in the project Python environment with the prerequisites for the existing Codex CLI provider. Use a clean SDK environment without inherited `ANTHROPIC_*` variables. No service key or persistent server setup is required.

```python
from agents.gpt_messages_bridge import MODEL, local_messages_client

with local_messages_client() as client:
    response = client.messages.create(
        model=MODEL,
        max_tokens=2048,
        messages=[{"role": "user", "content": "Explain a pore-size distribution."}],
    )
    print(response.content[0].text)
```

The helper uses direct HTTP transport for the local hop, disables redirects and client retries, and restricts the destination to the selected `127.0.0.1` port and `POST /v1/messages`. Each context has its own random in-memory key. Keep that key and the SDK client private. The model request itself reaches the configured GPT service through the existing CLI. The helper does not change proxy settings, write account credentials, load project settings or select an alternate provider. Send only data appropriate for that model service.

## Supported subset

- Alternate user and assistant messages, ending on a user turn. Use text, assistant `tool_use` proposals and user `tool_result` blocks containing text. Return exactly one result per proposed tool ID before any further user text.
- Custom tools accept an object input schema. Use automatic tool choice or a named required tool. Validate each returned name and its arguments against the host's schema and permissions before execution. The bridge never executes proposed tools.
- The SDK's streaming methods receive buffered SSE events after a complete model reply. They do not reduce first-token latency. The CLI supplies no token accounting. Usage counters are zero placeholders. The required `max_tokens` value sets a conservative UTF-8 byte limit on visible output. Over-budget text stops at a character boundary, and an over-budget tool batch fails as a whole.
- The request limit is 300,000 bytes, with two concurrent calls per bridge. Images, beta features, arbitrary upstream URLs, sampling options and unrecognized capabilities are rejected. The bridge does not expose an external listener or a standalone daemon.

## Verification

The default check uses a simulated provider over real loopback HTTP. Enable the extra live test only on a host already signed in to the GPT CLI. It performs two model turns, validates a proposed probe read, runs a harmless host-side fixture and checks that the response matches its freshly generated code.

```bash
python -B -m pytest -q -p no:cacheprovider tests/test_gpt_messages_bridge.py
BIMEM_LIVE_GPT_BRIDGE=1 python -B -m pytest -q -p no:cacheprovider tests/test_gpt_messages_bridge.py
```
