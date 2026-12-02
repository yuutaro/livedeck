import asyncio
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Thread

import pytest

from cheetsheet.core import Interview, InterviewSettings, Source, Speaker, Utterance
from cheetsheet.llm import LLMConfig, LLMError, OpenAIAnswerModel, _Citations
from cheetsheet.search import DocumentIndex


@pytest.fixture
def endpoint():
    requests = []
    unblock = Event()
    release = Event()
    mode = "stream"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            requests.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            if mode == "error":
                self.send_error(503, "internal private diagnostic")
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            try:
                self.chunk("演習を用意しました。[")
                if mode == "broken":
                    return
                unblock.wait(3)
                self.chunk("[S1]][[S999]]")
                self.chunk("", "stop")
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                release.set()

        def chunk(self, text, finish=None):
            chunk = {"id": "test", "created": 0, "model": "test", "object": "chat.completion.chunk",
                     "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": finish}]}
            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
            self.wfile.flush()

    def set_mode(value):
        nonlocal mode
        mode = value

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", requests, unblock, release, set_mode
        finally:
            unblock.set()
            release.wait(1) if requests and mode != "error" else None
            server.shutdown()
            thread.join()


def propose(base_url, timeout=2, *, temperature=None):
    interview = Interview()
    interview.record(Utterance(Speaker.USER, 1, 2, "音声処理を教えました。"))
    interview.record(Utterance(Speaker.INTERVIEWER, 3, 4, "どう教えましたか？"))
    index = DocumentIndex([Source("S1", "/private/reference.txt", 1, 1, "音声処理の演習を用意。")])
    model = OpenAIAnswerModel(LLMConfig(base_url, "test", timeout_s=timeout, temperature=temperature))
    return interview.propose(interview.snapshot(4), InterviewSettings(), index, model)


@pytest.mark.parametrize('temperature', [None, 0.0, 0.8])
def test_http_streams_before_completion_and_validates_citations(endpoint, temperature):
    url, requests, unblock, _, _ = endpoint

    async def run():
        stream = propose(url, temperature=temperature)
        first = await anext(stream)
        assert first.text == "演習を用意しました。" and first.citations == ()
        assert not unblock.is_set()
        unblock.set()
        return [item async for item in stream][-1]

    assert [source.id for source in asyncio.run(run()).citations] == ["S1"]
    ((path, body),) = requests
    assert path == "/v1/chat/completions"
    assert body["stream"] is True and body["model"] == "test"
    if temperature is None:
        assert 'temperature' not in body
    else:
        assert body['temperature'] == temperature
    payload = json.loads(body["messages"][1]["content"])
    assert payload["dialogue"][0] == {"speaker": "u", "text": "音声処理を教えました。"}
    assert "/private/" not in json.dumps(payload)


@pytest.mark.parametrize(("mode", "message"), [("error", "HTTP 503"), ("broken", "disconnected"), ("stream", "timed out")])
def test_http_failure_has_safe_error_and_no_retry(endpoint, mode, message):
    url, requests, _, _, set_mode = endpoint
    set_mode(mode)

    async def run():
        with pytest.raises(LLMError, match=message) as exc:
            async for _ in propose(url, timeout=0.25):
                pass
        assert "internal private" not in str(exc.value)

    asyncio.run(run())
    assert len(requests) == 1


def test_http_cancel_during_stream(endpoint):
    url, requests, _, _, _ = endpoint

    async def run():
        stream = propose(url)
        assert (await anext(stream)).text
        task = asyncio.create_task(anext(stream))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert await anext(stream, None) is None

    asyncio.run(run())
    assert len(requests) == 1


def test_citation_markers_split_at_every_character():
    parser = _Citations()
    parts = [parser.feed(char) for char in "案[[S123]]。 [補足][[S4]]"]
    assert "".join(delta.text for delta in parts) + parser.finish() == "案。 [補足]"
    assert [key for delta in parts for key in delta.citation_ids] == ["S123", "S4"]
