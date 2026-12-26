import base64
from pathlib import Path
from urllib.parse import parse_qs, quote_plus, urlparse

from langchain.tools import tool
from playwright.async_api import async_playwright


@tool
def read_file(path: str) -> str:
    """Open a file and return its contents."""
    return Path(path).read_text()


@tool
def write_file(path: str, content: str) -> str:
    """Overwrite an existing file with new content."""
    p = Path(path)
    if not p.exists():
        return f"{path} does not exist; use create_file."
    p.write_text(content)
    return f"Wrote {path}."


@tool
def create_file(path: str, content: str = "") -> str:
    """Create a new file, failing if it already exists."""
    p = Path(path)
    if p.exists():
        return f"{path} already exists; use write_file."
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    return f"Created {path}."


@tool
def delete_file(path: str) -> str:
    """Delete a file."""
    Path(path).unlink()
    return f"Deleted {path}."


@tool
def list_files(path: str) -> str:
    """List files in a directory."""
    p = Path(path)
    if not p.is_dir():
        return f"{path} is not a directory."
    files = [f.name for f in p.iterdir() if f.is_file()]
    return "\n".join(files) if files else "No files found."


def _bing_url(href: str) -> str:
    """Bing links go through a redirect; the real URL is base64 in its `u` param."""
    u = parse_qs(urlparse(href).query).get("u", [""])[0]
    if not u.startswith("a1"):
        return href
    u = u[2:]
    return base64.urlsafe_b64decode(u + "=" * (-len(u) % 4)).decode()


@tool
async def web_search(query: str) -> str:
    """Search the web (Bing, via local Chrome) and return the top results (title, url, snippet)."""
    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="chrome", headless=False)
        page = await browser.new_page()
        await page.goto(f"https://www.bing.com/search?q={quote_plus(query)}")
        results = []
        for r in (await page.locator("li.b_algo").all())[:5]:
            a = r.locator("h2 a").first
            snippet = r.locator("p").first
            results.append(
                f"{await a.text_content()}\n{_bing_url(await a.get_attribute('href'))}\n"
                f"{await snippet.text_content() if await snippet.count() else ''}"
            )
        await browser.close()
    return "\n\n".join(results) or "No results (Bing may have shown a bot check)."


TOOLS = [read_file, write_file, create_file, delete_file, list_files, web_search]
