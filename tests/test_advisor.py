import io
import json
from urllib.error import HTTPError

import httpx
from langchain_openai import ChatOpenAI

from autorerep import advisor
from autorerep.knowledge import KnowledgeBase
from autorerep.planning import ResearchInput, new_run


def test_models_check_never_saves_key_or_echoes_errors(monkeypatch):
    monkeypatch.setattr(advisor, "urlopen", lambda req, timeout: io.BytesIO(b'{"data":[{"id":"deepseek-flash"}]}'))
    assert advisor.check_model("token", "deepseek-flash")["ok"]
    assert not advisor.check_model("", "deepseek-flash")["ok"]
    assert not advisor.check_model("token", "other")["ok"]
    def failed(req, timeout):
        raise HTTPError(req.full_url, 401, "token", {}, None)
    monkeypatch.setattr(advisor, "urlopen", failed)
    result = advisor.check_model("token", "other")
    assert not result["ok"] and "token" not in result["message"]


def test_openai_wire_tool_and_json_through_real_langchain():
    def endpoint(req):
        body = json.loads(req.content)
        assert req.url.path == "/chat/completions" and body["thinking"] == {"type": "disabled"}
        if "tools" in body:
            assert len(body["tools"]) == 2
            reply = dict(role="assistant", content=None, tool_calls=[
                dict(id="k", type="function", function=dict(name="read_method",
                        arguments=json.dumps({"method_id": "M-F03-006"})))])
            reason = "tool_calls"
        else:
            assert any(m["role"] == "tool" and "主成分" in m["content"] for m in body["messages"])
            assert body["response_format"] == {"type":"json_object"}
            reply = dict(role="assistant", content=json.dumps(
                dict(applicable=True, interpretation="能检验", hypotheses=[])))
            reason = "stop"
        return httpx.Response(200, json=dict(
            id="unit-test", object="chat.completion", created=1200000, model="deepseek-flash",
            choices=[dict(index=0, finish_reason=reason, message=reply)],
            usage=dict(prompt_tokens=180, completion_tokens=30, total_tokens=210,
                       prompt_cache_hit_tokens=140, prompt_cache_miss_tokens=40)))
    with httpx.Client(transport=httpx.MockTransport(endpoint)) as http:
        api = ChatOpenAI(api_key="unit-test", base_url=advisor.API, http_client=http,
                         model="deepseek-flash", extra_body={"thinking":{"type":"disabled"}}, max_retries=0)
        run = new_run(ResearchInput(question="PCA 压缩", mode="auto"), "deepseek-flash")
        researcher = advisor.Advisor(None, "deepseek-flash", KnowledgeBase(), api)
        answer = researcher.ask(run, "explore", "test", {}, advisor.Exploration, tools=True)
        assert answer is not None and answer.applicable and not run["model_issue"]
        assert run["usage"] == {"requests": 2, "tokens": 420}
