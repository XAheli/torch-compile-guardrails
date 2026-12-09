#!/usr/bin/env python
"""Run the test server with small TCP buffers and logged flow control."""

import json
import runpy
import socket
import time


def main():
    from uvicorn.protocols.http.auto import AutoHTTPProtocol

    original_connection = AutoHTTPProtocol.connection_made
    original_pause = AutoHTTPProtocol.pause_writing
    original_resume = AutoHTTPProtocol.resume_writing

    def connection_made(self, transport):
        original_connection(self, transport)
        transport.get_extra_info("socket").setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        transport.set_write_buffer_limits(high=4096, low=1024)

    def event(self, name):
        print(
            json.dumps(
                {
                    "event": name,
                    "peer": self.client,
                    "write_buffer_bytes": self.transport.get_write_buffer_size(),
                    "unix_time_s": time.time(),
                }
            ),
            flush=True,
        )

    def pause(self):
        event(self, "test_transport_paused")
        return original_pause(self)

    def resume(self):
        event(self, "test_transport_resumed")
        return original_resume(self)

    AutoHTTPProtocol.connection_made = connection_made
    AutoHTTPProtocol.pause_writing = pause
    AutoHTTPProtocol.resume_writing = resume
    runpy.run_module("torch_compile_guardrails.integrations.vllm.server", run_name="__main__")


if __name__ == "__main__":
    main()
