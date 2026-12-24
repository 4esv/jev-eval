import pytest

from evaljev.runners import runner


@pytest.mark.parametrize("model, key", [("jev", "TYPESAFE_API_KEY"), ("openai/gpt-5.6-terra", "OPENROUTER_API_KEY")])
def test_a_missing_key_stops_before_any_call(monkeypatch, model, key):
    for k in ("TYPESAFE_API_KEY", "API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(SystemExit, match=f"missing API key: set one of {key}"):
        runner(model, None)
    monkeypatch.setenv(key, "k")
    assert callable(runner(model, None))


@pytest.mark.parametrize("model", ["laya", "laya@head=512,len=1024", "open-jev", "kev"])
def test_local_models_need_no_key(monkeypatch, model):
    for k in ("TYPESAFE_API_KEY", "API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    assert callable(runner(model, None))
