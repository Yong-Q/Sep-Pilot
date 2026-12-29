"""Bound the wait for useful output even while an SSE server sends comments."""
from __future__ import annotations

import json
import os
import time
import anthropic


class StreamIdleTimeout(Exception):
    """No model progress. The incomplete model turn must never dispatch."""


def idle_limit():
    try:
        seconds = float(os.environ.get('BIMEM_STREAM_IDLE_SECONDS', '60'))
    except ValueError:
        seconds = 60
    return seconds if 1 <= seconds <= 300 else 60


class ProgressDecoder:
    """Pass bytes to the SDK unchanged. Heartbeats do not extend the deadline."""

    def __init__(self, decoder, seconds):
        self.decoder = decoder
        self.seconds = seconds

    def iter_bytes(self, iterator):
        last = time.monotonic()

        def checked():
            for chunk in iterator:
                if time.monotonic() - last >= self.seconds:
                    raise StreamIdleTimeout
                yield chunk

        for event in self.decoder.iter_bytes(checked()):
            if event.event in ('content_block_start', 'content_block_delta', 'message_delta'):
                # Thinking, tool argument and text deltas all count as progress.
                last = time.monotonic()
            elif event.event in ('message', None) and event.data:
                try:
                    kind = json.loads(event.data).get('type')
                except (ValueError, AttributeError):
                    kind = None
                if kind in ('content_block_start', 'content_block_delta', 'message_delta'):
                    last = time.monotonic()
            yield event


class ProgressClient(anthropic.Anthropic):
    def _make_sse_decoder(self):
        return ProgressDecoder(super()._make_sse_decoder(), idle_limit())
