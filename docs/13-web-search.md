# 13 — Web search

**Code:** [`src/harness/tools.py`](../src/harness/tools.py) (`web_search`, `_bing_url`)

## Context

Research needs web search. The constraint: free, no paid account.

## What was tried, in order

| Option | Result |
|---|---|
| DuckDuckGo via `ddgs` (free, no key) | **Blocked**: DuckDuckGo answered with a bot challenge (HTTP 202) and every backend returned nothing. Not worked around — bypassing bot checks is off-limits. |
| Tavily (`langchain-tavily`, LangChain's official integration) | Implemented; the Tavily site returned a CloudFront 403 for the user's browser. Removed. |
| Ollama web search (`ollama.Client().web_search`) | The key worked, but the account needed usage credits (HTTP 402). Removed. |
| Brave Search API | Implemented with `httpx`; requires an account/key the user didn't want to pay for. Replaced. |
| SearXNG (self-hosted metasearch in Docker) | Recommended as the sturdiest free option; not chosen. |
| **Bing through local Chrome (Playwright)** | **Current.** Google and DuckDuckGo showed bot checks through automation; Bing returned results. |

## Current design

- Playwright launches the installed Chrome (`channel="chrome"`) with a fresh profile (not your logged-in one), searches Bing, takes the top 5 results (title, real URL, snippet). Bing wraps links in a redirect; `_bing_url` decodes the real address from the base64 `u` parameter.
- `headless=False` (a Chrome window opens briefly per search): a visible window got correct results in 2/3 test queries vs. 0/3 headless.
- Registered read-only, no approval, 30s timeout, rate group `bing` (max 2 at once).

## Known limitations

- **Unreliable results:** Bing often serves unrelated pages to automated browsers ("what is LangGraph" → Linux.org, AJIO, WhatsApp). The only "fix" would be disguising automation, which we won't do.
- Slow (a browser per search) and opens windows.
- Breaks if Bing changes its HTML.
- CAPTCHA/junk pages come back as if they were results.
- Snippets only; workers tried to `read_file` result URLs.

## Future work

- **SearXNG** as the primary search (free, no key, JSON API, no browser), with the browser as a fallback.
- CAPTCHA / unrelated-result detection that returns an error instead of junk.
- A `fetch_url` tool to read the pages behind results.
- Today's date in prompts so queries aren't stale.
