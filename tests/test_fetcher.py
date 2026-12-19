from lead_enricher.fetcher import Fetcher, looks_like_challenge, looks_like_js_shell


def test_js_shell_and_challenge_detection():
    shell = "<html><body><div id='root'></div>" + "<script src='a.js'></script>" * 4
    assert looks_like_js_shell(shell)
    assert not looks_like_js_shell("<html><body>" + "<p>real text</p>" * 200 + "</body></html>")
    assert looks_like_challenge(403, "<title>Just a moment...</title>")
    assert looks_like_challenge(200, "<title>Attention Required! | Cloudflare</title>")
    assert not looks_like_challenge(200, "<p>" + "content " * 500 + "</p>")


async def test_fetch_failures_are_returned_not_raised(mock_web, settings):
    async with Fetcher(settings) as f:
        ok = await f.fetch(mock_web["acme"] + "/about")
        assert ok.ok and ok.status == 200
        missing = await f.fetch(mock_web["acme"] + "/nope")
        assert not missing.ok and missing.status == 404
        robots = await f.fetch(mock_web["acme"] + "/private/x")
        assert not robots.ok and "robots" in robots.error
        blocked = await f.fetch(mock_web["blocked"] + "/")
        assert not blocked.ok and blocked.blocked
        slow = await f.fetch(mock_web["slow"] + "/")
        assert not slow.ok and "Timeout" in slow.error
        dead = await f.fetch(mock_web["dead"] + "/")
        assert not dead.ok and dead.status is None
