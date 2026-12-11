# /// script
# requires-python = ">=3.10"
# dependencies = ["markdown"]
# ///
"""Turn blog/post.md into blog/post.html, a page to copy into Medium, and check the post.

    uv run scripts/blog_page.py            # images from GitHub, for pasting into Medium
    uv run scripts/blog_page.py --local    # images from this folder, to preview before a push

Medium has no Markdown import, but it keeps headings, lists, links, code blocks and pictures
that are pasted from a web page. Pictures only come along if Medium can download them, so the
page points at the public copies on GitHub unless --local is given.

In post.md, a picture is one line followed by its caption in asterisks:

    ![what the picture shows](../figures/task.png)
    *The caption.*

Medium has two heading sizes. We could not test how it sizes a pasted <h2> or <h3>, so the page
uses the tags at the two ends: a section (## in post.md) becomes an <h1>, like the title, and a
subsection (###) becomes an <h4>, like the subtitle.

The checks are Medium's limits: code no wider than 70 characters, and every picture present.
"""

import argparse
import re
from pathlib import Path

import markdown

BLOG = Path(__file__).resolve().parent.parent / "blog"
GITHUB = "https://raw.githubusercontent.com/Ruichu-Xia/soccer-graph-forecast/main/"
MAX_WIDTH, MAX_LINES = 70, 18  # a code block wider than this scrolls sideways on Medium
PICTURE = re.compile(r'<p><img alt="([^"]*)" src="([^"]*)" />\s*<em>(.*?)</em></p>', re.DOTALL)
PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
  body {{ max-width: 720px; margin: 40px auto; padding: 0 16px; color: #242424;
         font: 19px/1.6 Georgia, "Times New Roman", serif; background: #fff; }}
  h1, h4 {{ font-family: Helvetica, Arial, sans-serif; line-height: 1.25; }}
  h1.section {{ font-size: 1.5em; margin-top: 2em; }}
  h4 {{ font-size: 1.12em; margin: 1.7em 0 0.4em; }}
  h4.subtitle {{ font-size: 1.2em; font-weight: 400; color: #6b6b6b; margin-top: -8px; }}
  figure {{ margin: 32px 0; text-align: center; }}
  img {{ max-width: 100%; height: auto; }}
  figcaption {{ font: 14px/1.4 Helvetica, Arial, sans-serif; color: #6b6b6b; margin-top: 8px; }}
  pre {{ background: #f6f6f6; padding: 16px; overflow-x: auto; font-size: 14px; line-height: 1.45; }}
  code {{ font-family: Menlo, Consolas, monospace; font-size: 0.85em; }}
</style></head>
<body>
{body}
</body></html>
"""


def check(text: str) -> list[str]:
    """Return what is wrong with the post: wide or long code, missing pictures."""
    problems = []
    for block in re.findall(r"```python\n(.*?)```", text, re.DOTALL):
        lines = block.rstrip("\n").split("\n")
        if len(lines) > MAX_LINES:
            problems.append(f"code block of {len(lines)} lines: {lines[0]}")
        problems += [f"{len(line)} characters wide: {line}" for line in lines
                     if len(line) > MAX_WIDTH]
    for path in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text):
        if not (BLOG / path).exists():
            problems.append(f"missing picture: {path}")
    return problems


def public(path: str) -> str:
    """The address of a picture's public copy on GitHub."""
    return GITHUB + str((BLOG / path).resolve().relative_to(BLOG.parent))


def to_html(text: str, local: bool) -> str:
    """Render the post, with each picture and its caption as one figure."""
    body = markdown.markdown(text, extensions=["fenced_code", "sane_lists"])
    body, pictures = PICTURE.subn(
        lambda m: (f'<figure><img alt="{m[1]}" src="{m[2] if local else public(m[2])}">'
                   f"<figcaption>{m[3]}</figcaption></figure>"), body)
    if pictures != text.count("\n!["):
        raise ValueError("a picture is not followed by a caption in asterisks")
    # The line under the title is the subtitle.
    body = re.sub(r"(</h1>\s*)<p><em>(.*?)</em></p>", r'\1<h4 class="subtitle">\2</h4>', body,
                  count=1)
    title = re.search(r"<h1>(.*?)</h1>", body)[1]
    # Sections and subsections get the two heading tags Medium is sure to keep apart.
    body = (body.replace("<h2>", '<h1 class="section">').replace("</h2>", "</h1>")
            .replace("<h3>", "<h4>").replace("</h3>", "</h4>"))
    return PAGE.format(title=title, body=body)


def main() -> None:
    """Check the post, write the page, and print what a reader will get."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--local", action="store_true", help="use the pictures in this folder")
    args = parser.parse_args()
    text = (BLOG / "post.md").read_text()
    problems = check(text)
    for problem in problems:
        print("PROBLEM", problem)
    (BLOG / "post.html").write_text(to_html(text, args.local))
    words = len(re.sub(r"!\[[^\]]*\]\([^)]*\)|\]\([^)]*\)", " ", text).split())
    pictures, snippets = text.count("\n!["), text.count("```python")
    print(f"wrote {BLOG / 'post.html'}: {words} words, {pictures} pictures, {snippets} code "
          f"blocks, about {words / 265 + pictures * 0.1:.0f} minutes to read")
    raise SystemExit(1 if problems else 0)


if __name__ == "__main__":
    main()
