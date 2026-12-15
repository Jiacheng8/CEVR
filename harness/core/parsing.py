"""Parse model replies: fenced code blocks and the DONE signal."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# Opening fence at the start of a line: ```lang (anything after the language is ignored).
_OPEN = re.compile(r"^[ \t]*```[ \t]*([A-Za-z0-9_+.-]*)[^\n]*\n", re.M)
# Closing fence: a line that is only ``` (optionally indented).
_CLOSE = re.compile(r"^[ \t]*```[ \t]*$", re.M)
# A line consisting of DONE, optionally decorated (**DONE**, `DONE`, DONE.)
_DONE = re.compile(r"^[\s*_`>#\-]*DONE[\s*_`.!]*$", re.M)


@dataclass
class ParsedReply:
    blocks: list[str] = field(default_factory=list)          # code of accepted languages, in order
    block_langs: list[str] = field(default_factory=list)     # fence language of each accepted block (same order)
    ignored_languages: list[str] = field(default_factory=list)  # fenced blocks in other languages
    truncated_block: bool = False                             # an opening fence that never closed
    has_done: bool = False

    @property
    def any_fence(self) -> bool:
        return bool(self.blocks or self.ignored_languages or self.truncated_block)

    @property
    def is_done(self) -> bool:
        """Finished = no code block at all and a standalone DONE line."""
        return self.has_done and not self.any_fence


def parse_reply(text: str, languages: list[str]) -> ParsedReply:
    langs = {l.lower() for l in languages}
    out = ParsedReply()
    pos = 0
    outside: list[str] = []
    while True:
        m = _OPEN.search(text, pos)
        if not m:
            outside.append(text[pos:])
            break
        outside.append(text[pos:m.start()])
        lang = m.group(1).lower()
        c = _CLOSE.search(text, m.end())
        if not c:
            out.truncated_block = True
            break
        body = text[m.end():c.start()]
        if lang in langs or (not lang and len(langs) == 1 and "svg" in langs and "<svg" in body):
            out.blocks.append(body.rstrip("\n"))
            out.block_langs.append(lang or "svg")
        elif lang == "xml" and "svg" in langs and "<svg" in body:
            out.blocks.append(body.rstrip("\n"))  # tolerate ```xml for an SVG document
            out.block_langs.append("svg")
        else:
            out.ignored_languages.append(lang or "(none)")
        pos = c.end()
    out.has_done = bool(_DONE.search("".join(outside)))
    return out
