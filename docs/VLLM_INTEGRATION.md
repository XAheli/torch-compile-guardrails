# Serving integration

The library provides a batch-one reference and a fixed lockstep batch reference.
It does not provide a supported production vLLM integration.

An engine adapter must carry these fields with every score:

- Request ID and epoch.
- Candidate token ID and generated position.
- Position covered by the score and readiness state.
- Score, validity and policy identity.

Preserve the mapping through scheduling, cache preemption, slot reuse and stream
serialization. Release bytes only after the relevant candidate is consumed and
approved. A shared mutable model attribute is not a request-safe score channel.

Check interleaving, cancellation, disconnects, stale/duplicate scores, timeouts,
EOS, final tokens and stop strings at the actual client boundary before load
benchmarks. Speculative decoding additionally needs accepted-token mapping and
cache/state rollback.

Keep patched forks and unmodified official integrations distinct. Compare
resources, offered load, completion/first-text latency and delivered content
under the same supported configuration.
