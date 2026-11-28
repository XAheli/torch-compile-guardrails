from torch_compile_guardrails.experiments.study.live_policies import ChunkSink


def test_live_chunk_sink_flushes_only_complete_or_successful_final_chunk():
    emitted = []
    sink = ChunkSink(4, lambda tokens: emitted.append(list(tokens)))
    for token in range(6):
        sink.approve(token)
    assert emitted == [[0, 1, 2, 3]]
    sink.finish(complete=False)
    assert emitted == [[0, 1, 2, 3]]

    sink = ChunkSink(4, lambda tokens: emitted.append(list(tokens)))
    sink.approve(7)
    sink.approve(8)
    sink.finish(complete=True)
    assert emitted[-1] == [7, 8]
