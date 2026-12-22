import pytest
import requests

from backend.rag.config import RAGSettings
from backend.rag.exceptions import (MalformedResponseError, MissingAPIKeyError, RateLimitError, SourceAuthError,
                            SourceHTTPError, SourceTimeoutError)
from backend.rag.mocks import FakeResponse, ScriptedSession
from backend.rag.query_builder import build_query
from backend.rag.source_clients import FactCheckClient, GDELTClient, NewsAPIClient
from tests.rag_module.conftest import load

Q = build_query("claim-001", "The Old Mill Bridge reopened to traffic on March 3.")


def client(cls, settings, script):
    sleeps = []
    c = cls(settings, ScriptedSession(script), sleep=sleeps.append)
    return c, sleeps


# ---------------------------------------------------------------- NewsAPI
def test_newsapi_success_normalises_and_preserves_metadata(settings):
    c, _ = client(NewsAPIClient, settings, [FakeResponse(200, load("newsapi_response.json"))])
    fetch = c.search(Q)
    assert fetch.source == "newsapi"
    assert len(fetch.records) == 6          # 7 items; "[Removed]" skipped; the URL-less one is kept here and dropped later by the processor
    assert fetch.skipped == 1               # the [Removed] item
    first = fetch.records[0]
    assert first.url == "https://ledger.example.org/2026/02/tram-budget"
    assert first.publisher == "Riverton Daily Ledger"
    assert first.published_at == "2026-02-10T09:30:00+00:00"
    assert first.source_type == "newsapi" and first.text_kind == "snippet" and first.truncated is True
    assert "[+1204" not in first.text      # truncation marker removed, not shown as article text


def test_newsapi_sends_key_in_header_and_timeout(settings):
    c, _ = client(NewsAPIClient, settings, [FakeResponse(200, {"status": "ok", "articles": []})])
    c.search(Q)
    call = c.session.calls[0]
    assert call["headers"]["X-Api-Key"] == "test-newsapi-key"
    assert "test-newsapi-key" not in str(call["params"])
    assert call["timeout"] == settings.request_timeout_s


def test_newsapi_empty_result(settings):
    c, _ = client(NewsAPIClient, settings, [FakeResponse(200, {"status": "ok", "totalResults": 0, "articles": []})])
    assert c.search(Q).records == []


@pytest.mark.parametrize("payload", [[], "oops", {"status": "ok", "articles": "nope"}, {"foo": 1}])
def test_newsapi_malformed_payload(settings, payload):
    c, _ = client(NewsAPIClient, settings, [FakeResponse(200, payload)])
    with pytest.raises(MalformedResponseError):
        c.search(Q)


def test_newsapi_tolerates_missing_fields_and_junk_items(settings):
    payload = {"status": "ok", "articles": [{"url": "https://a.example.org/x"}, "junk", 5, None,
                                             {"title": "T", "url": "https://b.example.org/y", "source": "notadict"}]}
    c, _ = client(NewsAPIClient, settings, [FakeResponse(200, payload)])
    fetch = c.search(Q)
    assert len(fetch.records) == 2 and fetch.skipped == 3
    assert fetch.records[0].title is None and fetch.records[0].publisher is None and fetch.records[0].published_at is None


def test_newsapi_invalid_json_body(settings):
    c, _ = client(NewsAPIClient, settings, [FakeResponse(200, text="<html>gateway</html>")])
    with pytest.raises(MalformedResponseError):
        c.search(Q)


def test_newsapi_error_payload_codes(settings):
    c, _ = client(NewsAPIClient, settings, [FakeResponse(200, {"status": "error", "code": "rateLimited"})])
    with pytest.raises(RateLimitError):
        c.search(Q)
    c, _ = client(NewsAPIClient, settings, [FakeResponse(200, {"status": "error", "code": "apiKeyInvalid"})])
    with pytest.raises(SourceAuthError):
        c.search(Q)


# ------------------------------------------------------- resilience (shared logic)
def test_timeout_retries_then_raises(settings):
    c, sleeps = client(NewsAPIClient, settings, [requests.Timeout("x")])
    with pytest.raises(SourceTimeoutError):
        c.search(Q)
    assert len(c.session.calls) == settings.max_retries + 1      # bounded retries
    assert len(sleeps) == settings.max_retries


def test_timeout_then_success(settings):
    ok = FakeResponse(200, {"status": "ok", "articles": []})
    c, _ = client(NewsAPIClient, settings, [requests.ConnectTimeout("x"), ok])
    assert c.search(Q).records == []
    assert len(c.session.calls) == 2


def test_connection_error_is_http_error_without_leaking_details(settings):
    c, _ = client(NewsAPIClient, settings, [requests.ConnectionError("https://newsapi.org/?apiKey=SECRET")])
    with pytest.raises(SourceHTTPError) as e:
        c.search(Q)
    assert "SECRET" not in str(e.value)


def test_rate_limit_long_retry_after_fails_fast(settings):
    c, sleeps = client(NewsAPIClient, settings, [FakeResponse(429, {}, headers={"Retry-After": "3600"})])
    with pytest.raises(RateLimitError) as e:
        c.search(Q)
    assert e.value.retry_after == 3600 and len(c.session.calls) == 1 and sleeps == []


def test_rate_limit_short_retry_after_waits_then_succeeds(settings):
    ok = FakeResponse(200, {"status": "ok", "articles": []})
    c, sleeps = client(NewsAPIClient, settings, [FakeResponse(429, {}, headers={"Retry-After": "2"}), ok])
    c.search(Q)
    assert sleeps == [2.0]


def test_rate_limit_without_header_exhausts_retries(settings):
    c, _ = client(NewsAPIClient, settings, [FakeResponse(429, {})])
    with pytest.raises(RateLimitError):
        c.search(Q)
    assert len(c.session.calls) == settings.max_retries + 1


def test_server_error_retried_client_error_not(settings):
    c, _ = client(NewsAPIClient, settings, [FakeResponse(503, {})])
    with pytest.raises(SourceHTTPError):
        c.search(Q)
    assert len(c.session.calls) == settings.max_retries + 1
    c, _ = client(NewsAPIClient, settings, [FakeResponse(400, {})])
    with pytest.raises(SourceHTTPError):
        c.search(Q)
    assert len(c.session.calls) == 1


def test_auth_error_not_retried(settings):
    c, _ = client(NewsAPIClient, settings, [FakeResponse(401, {})])
    with pytest.raises(SourceAuthError):
        c.search(Q)
    assert len(c.session.calls) == 1


# ------------------------------------------------------------- missing API keys
def test_missing_keys_raise_without_http_call():
    s = RAGSettings()  # no keys
    for cls, env in ((NewsAPIClient, "NEWSAPI_KEY"), (FactCheckClient, "GOOGLE_FACTCHECK_API_KEY")):
        c, _ = client(cls, s, [FakeResponse(200, {})])
        assert not c.is_configured()
        with pytest.raises(MissingAPIKeyError) as e:
            c.search(Q)
        assert env in str(e.value) and c.session.calls == []


# ----------------------------------------------------------------------- GDELT
def test_gdelt_success_title_only_and_dates(settings):
    c, _ = client(GDELTClient, settings, [FakeResponse(200, load("gdelt_response.json"))])
    fetch = c.search(Q)
    assert len(fetch.records) == 2
    r = fetch.records[0]
    assert r.text_kind == "title_only" and r.text == r.title        # no invented article body
    assert r.publisher == "tramwatch.example.com"
    assert r.published_at == "2026-02-10T10:15:00+00:00"
    assert c.is_configured()                                         # no key needed


def test_gdelt_empty_body_and_empty_object_mean_no_results(settings):
    for resp in (FakeResponse(200, text=""), FakeResponse(200, {})):
        c, _ = client(GDELTClient, settings, [resp])
        assert c.search(Q).records == []


def test_gdelt_plain_text_error_is_malformed(settings):
    c, _ = client(GDELTClient, settings, [FakeResponse(200, text="The specified phrase is too short.")])
    with pytest.raises(MalformedResponseError):
        c.search(Q)


def test_gdelt_skips_items_without_url(settings):
    c, _ = client(GDELTClient, settings, [FakeResponse(200, {"articles": [{"title": "x"}, {"url": "https://a.example.org/1", "title": "ok"}]})])
    f = c.search(Q)
    assert len(f.records) == 1 and f.skipped == 1


def test_gdelt_query_has_language_filter_and_skips_empty_query(settings):
    c, _ = client(GDELTClient, settings, [FakeResponse(200, {})])
    c.search(Q)
    assert "sourcelang:english" in c.session.calls[0]["params"]["query"]
    empty = Q.model_copy(update={"gdelt": ""})
    assert c.search(empty).records == [] and len(c.session.calls) == 1


# ----------------------------------------------------------------- Fact Check
def test_factcheck_success(settings):
    c, _ = client(FactCheckClient, settings, [FakeResponse(200, load("factcheck_response.json"))])
    fetch = c.search(Q)
    r = fetch.records[0]
    assert r.source_type == "factcheck" and r.text_kind == "factcheck_summary"
    assert r.url == "https://factcheck.example.org/old-mill-bridge" and r.publisher == "Example FactCheck"
    assert r.extra["textual_rating"] == "Partly true"
    assert "Partly true" in r.text


def test_factcheck_no_claims_key_is_empty(settings):
    c, _ = client(FactCheckClient, settings, [FakeResponse(200, {})])
    assert c.search(Q).records == []


def test_factcheck_multiple_reviews_and_bad_items(settings):
    payload = {"claims": [{"text": "c", "claimReview": [{"url": "https://a.example.org/1", "textualRating": "False"},
                                                         {"url": "https://b.example.org/2", "textualRating": "True"}, {"nourl": 1}]},
                          {"text": "no reviews"}, "junk"]}
    c, _ = client(FactCheckClient, settings, [FakeResponse(200, payload)])
    f = c.search(Q)
    assert [r.url for r in f.records] == ["https://a.example.org/1", "https://b.example.org/2"]
    assert f.skipped == 3


def test_factcheck_malformed_and_error_object(settings):
    c, _ = client(FactCheckClient, settings, [FakeResponse(200, {"claims": "x"})])
    with pytest.raises(MalformedResponseError):
        c.search(Q)
    c, _ = client(FactCheckClient, settings, [FakeResponse(200, {"error": {"message": "key=SECRET"}})])
    with pytest.raises(SourceHTTPError) as e:
        c.search(Q)
    assert "SECRET" not in str(e.value)


