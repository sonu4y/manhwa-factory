"""Reads a story file (see README, "Story format") into chapters, panels and lines."""
import re
from dataclasses import dataclass, field

MOODS = ("calm", "tense", "sad")
NARRATOR = "N"


@dataclass
class Character:
    id: str
    name: str
    voice: str
    look: str
    outfit: str = ""


@dataclass
class Line:
    speaker: str
    text: str
    thought: bool = False


@dataclass
class Panel:
    cast: list
    desc: str
    lines: list = field(default_factory=list)


@dataclass
class Chapter:
    title: str
    mood: str
    panels: list = field(default_factory=list)


@dataclass
class Story:
    title: str
    characters: dict
    say: dict
    chapters: list

    @property
    def panels(self):
        return [p for c in self.chapters for p in c.panels]

    @property
    def words(self):
        return sum(len(l.text.split()) for p in self.panels for l in p.lines)


def parse(text):
    title, chars, say, chapters = "", {}, {}, []
    for n, raw in enumerate(text.splitlines(), 1):
        s = raw.strip()
        if not s:
            continue

        def bad(why):
            return ValueError(f"story line {n}: {why}: {s[:80]}")

        if s.startswith("## "):
            head, _, mood = s[3:].partition("|")
            mood = mood.strip() or "calm"
            if mood not in MOODS:
                raise bad(f"mood must be one of {MOODS}")
            chapters.append(Chapter(head.strip(), mood))
        elif s.startswith("# "):
            title = s[2:].strip()
        elif s.startswith("@say"):
            parts = [x.strip() for x in s.split("|")]
            if len(parts) != 3:
                raise bad("expected @say | word | sounds like")
            say[parts[1]] = parts[2]
        elif s.startswith("@"):
            parts = [x.strip() for x in s[1:].split("|")]
            if len(parts) not in (4, 5):
                raise bad("expected @id | name | voice | look | usual outfit")
            chars[parts[0]] = Character(*parts)
        elif s.startswith("["):
            m = re.fullmatch(r"\[([^|\]]*)\|(.+)\]", s)
            if not m or not chapters:
                raise bad("expected [cast | description] inside a chapter")
            cast = [c.strip() for c in m[1].split(",") if c.strip()]
            for c in cast:
                if c not in chars:
                    raise bad(f"unknown character {c!r}")
            chapters[-1].panels.append(Panel(cast, m[2].strip()))
        else:
            m = re.match(r"(\w+)(~?):\s*(.+)", s)
            if not m:
                raise bad("not a line of dialogue")
            if m[1] != NARRATOR and m[1] not in chars:
                raise bad(f"unknown speaker {m[1]!r}")
            if not chapters or not chapters[-1].panels:
                raise bad("dialogue before the first panel")
            chapters[-1].panels[-1].lines.append(Line(m[1], m[3], bool(m[2])))
    if not title or not chapters:
        raise ValueError("story needs a '# title' and at least one '## chapter'")
    for c in chapters:
        if not c.panels or any(not p.lines for p in c.panels):
            raise ValueError(f"chapter {c.title!r} has a panel with no lines")
    return Story(title, chars, say, chapters)
