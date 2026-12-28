"""Writes a new story with Gemini's free tier, one chapter at a time, in the story format."""
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import story as story_mod

MODELS = "gemini-3.8-flash,gemini-3.6-flash,gemini-3.5-flash-lite"

RULES = """You write ORIGINAL manhwa stories told like a Chinese short drama: betrayal, a comeback, hidden identities,
clever revenge, slow romance, a hook at the end of every chapter except the last. Never reuse names or plots from existing works.
The male lead tells the whole story in the first person ("I"), past tense, simple spoken English, short sentences, dry humour.
He narrates everything. What other characters say aloud is spoken by their own voices. All names are Chinese.
Keep it suitable for a general audience: no sexual content, no gore."""

FORMAT = """Reply with ONLY this chapter, in this exact format:
## Chapter N: Title | mood          (mood is calm, tense or sad)
[cast ids | picture description as short comma-separated tags: pose, expression, clothes, place, light]
N: narration by the lead
id: words that this character says aloud, without quotation marks
Example:
[mo | running, panicked, wet hair, city street, heavy rain, evening]
N: I ran six kilometers in the rain that evening, in my only good shoes, because the last bus had left without me.
[xue | cold stare, sitting behind desk, luxury office]
N: She looked at my shoes for a long time. Then she said,
xue: You are eleven minutes late. Explain.
Draw what the lead and the others are DOING in that line. Show people, not objects, and never write text or signs into a picture.
Use 12 to 14 [ ] panels, each followed by 25 to 45 words in one to three lines. The lead's own words
and thoughts stay in N: lines. Let the others speak about 5 to 8 times in a chapter, one to three sentences each. At most 2 cast ids in a panel; leave the part before | empty
and add "no humans" for scenery. About 420 words of narration in total. No markdown, no other text."""


def ask(prompt, temperature=1.0):
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise SystemExit("Writing a new story needs a GEMINI_API_KEY (free at aistudio.google.com).")
    body = json.dumps({"contents": [{"parts": [{"text": prompt}]}],
                       "generationConfig": {"temperature": temperature}}).encode()
    err = ""
    for wait in (0, 20, 60):
        time.sleep(wait)
        for model in (os.environ.get("GEMINI_MODELS") or MODELS).split(","):
            req = urllib.request.Request(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model.strip()}:generateContent", body,
                {"Content-Type": "application/json", "x-goog-api-key": key})
            try:
                with urllib.request.urlopen(req, timeout=180) as r:
                    data = json.load(r)
                text = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"]).strip()
                return re.sub(r"^```\w*\n|\n?```$", "", text)
            except (urllib.error.URLError, KeyError, IndexError, TimeoutError) as ex:
                err = f"{model}: {ex}"
    raise SystemExit("Gemini did not answer: " + err)


def new_idea(past):
    """One fresh story idea that is unlike everything made so far."""
    done = "\n".join(past[-60:]) or "(none)"
    idea = ask(f"{RULES}\n\nALREADY MADE\n{done}\n\nInvent one new story idea with a different hook, job and setting from all of "
               "those. Reply with ONLY one or two plain sentences.", 1.2)
    return " ".join(idea.split())


def blurb(story):
    """The text for under the video."""
    lines = " ".join(l.text for p in story.panels[:40] for l in p.lines)

    def check(text):
        parts = [x.strip() for x in text.strip().split("\n") if x.strip()]
        if len(parts) != 2 or not parts[1].lower().startswith("tags:"):
            raise ValueError("expected exactly two lines, the second one starting with 'Tags:'")
    text = _checked(f"Write the YouTube description for a narrated manhwa story called {story.title!r}. It begins: {lines}\n\n"
                    "Reply with ONLY two lines. Line 1: two or three exciting sentences that do not give away the ending. "
                    "Line 2: 'Tags:' and then 8 to 12 short search tags, separated by commas.", check)
    first, second = [x.strip() for x in text.strip().split("\n") if x.strip()]
    clean = str.maketrans("", "", "<>#\"")                     # YouTube rejects angle brackets
    tags = [t.strip().translate(clean)[:30] for t in second[5:].split(",") if t.strip()]
    return {"description": first.translate(clean), "tags": tags[:12]}


VOICES = {"-", "af_heart", "af_bella", "bf_emma", "af_nicole", "bf_isabella", "am_fenrir", "am_puck", "bm_fable", "bm_george"}


def _head_ok(text, dummy):
    story = story_mod.parse(text + dummy)
    strange = {c.voice for c in story.characters.values() if c.voice.split(":")[0] not in VOICES}
    if strange:
        raise ValueError(f"unknown voices: {', '.join(strange)}")
    if not 4 <= len(story.characters) <= 9:
        raise ValueError("expected 5 to 9 characters")
    if len(story.title) > 95 or re.search("[<>]", story.title):
        raise ValueError("the title must be under 95 characters, without < or >")
    if not next(iter(story.characters.values())).look.startswith("1boy"):
        raise ValueError("the first character must be the male lead, with a look that starts with 1boy")


def _chapter_ok(text, head):
    story = story_mod.parse(head + "\n" + text)
    if len(story.chapters) != 1:
        raise ValueError("expected exactly one chapter")
    if not 10 <= len(story.panels) <= 18:
        raise ValueError(f"it has {len(story.panels)} panels, expected 12 to 14")
    if not 340 <= story.words <= 560:
        raise ValueError(f"it has {story.words} words of narration, expected about 420")
    if any(len(p.cast) > 2 for p in story.panels):
        raise ValueError("a panel can have at most 2 cast ids")
    lead = next(iter(story.characters))
    if any(l.speaker == lead for p in story.panels for l in p.lines):
        raise ValueError(f"the lead {lead} is the narrator, so his words belong in N: lines")


def _checked(prompt, check, tries=4):
    note = ""
    for _ in range(tries):
        text = ask(prompt + note)
        try:
            check(text)
            return text
        except ValueError as ex:
            note = f"\n\nYour last reply was rejected: {ex}. Fix that and send it again."
    raise SystemExit(f"The writer kept breaking the format{note}")


def write(idea, cfg, folder):
    dummy = "\n## x | calm\n[ | x]\nN: x\n"
    head = _checked(f"""{RULES}
Idea: {idea}
Reply with ONLY the title and 5 to 9 characters, the lead first, in this exact format:
# Title
@id | Name | voice | 1girl or 1boy, age tag, hair, eyes, one lasting accessory | usual modest outfit, long sleeves
@say | Name | how an English speaker would spell its sound
ids are short lowercase words. The lead's voice is -. Give everybody else a different voice.
Women: af_heart (warm, best for the heroine), af_bella, bf_emma, af_nicole, bf_isabella:0.86 (old). Men: am_fenrir, am_puck, bm_fable, bm_george (older). Add one @say line for each single word of a Chinese name that an English
voice would get wrong, for example: @say | Qiao | Chyow. The title is a hook of at most 90 characters, told by the lead as "I".
Looks are comma-separated picture tags; the lead is: 1boy, young man, ..., slim, handsome,
fair skin. A grown woman starts with: 1girl, adult woman. An old one with: 1girl, old woman, elderly, wrinkled skin.""",
                    lambda t: _head_ok(t, dummy))
    count = round((cfg["min_minutes"] + 6) * 184 / 420)     # narration runs at about 182 words a minute
    plan = ask(f"{RULES}\n{head}\nIdea: {idea}\nOutline exactly {count} chapters, two sentences each, numbered. "
               "Plant clues early and pay them off. The last chapter gives a full, happy ending.")
    body = ""
    for n in range(1, count + 1):
        print(f"writing chapter {n} of {count}")
        body += "\n" + _checked(
            f"{RULES}\n\nCHARACTERS\n{head}\n\nOUTLINE\n{plan}\n\nSTORY SO FAR\n{body or '(nothing yet)'}\n\n"
            f"Write chapter {n} of {count}.\n{FORMAT}", lambda t: _chapter_ok(t, head)) + "\n"
    story = story_mod.parse(head + body)
    slug = re.sub(r"[^a-z0-9]+", "_", story.title.lower()).strip("_")[:60]
    path = Path(folder) / f"{slug}.txt"
    if path.exists():
        path = path.with_name(f"{slug}_{int(time.time())}.txt")
    path.write_text(head + "\n" + body, encoding="utf-8")
    return path
