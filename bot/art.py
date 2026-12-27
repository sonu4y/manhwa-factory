"""Draws one picture per panel with a free anime model (MeinaMix + LCM speed-up), on GPU or CPU.

Each picture is composed small, then redrawn larger for clean line work. When two characters share a
panel each one gets their own half of the prompt, so their hair and clothes do not get mixed up.
"""
import hashlib
import re
import time
from pathlib import Path

from PIL import Image

_kit = None
VERSION = 7          # raise when the drawing method changes, so old pictures are redrawn


CLOTHES = re.compile(r"\b(gown|dress|suit|blouse|coat|robe|blazer|nightgown|sash|disguise)\b")


FEELINGS = {
    r"laugh|giggl": "laughing, open mouth, big smile, closed eyes",
    r"overjoyed|cheering|happy|excited|cheerful": "happy, big smile, open mouth",
    r"cry|tears|teary": "crying, tears, sad eyes",
    r"shock|stunned|jaw dropped|panick|terrified": "surprised, wide-eyed, open mouth, sweatdrop",
    r"angry|furious": "angry, frown, glaring, clenched teeth",
    r"embarrass|blush|shy": "blush, embarrassed, looking away",
    r"smirk|sly|smug|sinister|mischievous": "smirk, confident grin",
    r"smile|smiling": "smile, gentle eyes",
}


def feeling(desc):
    """Spells expressions out; the art model plays them down otherwise."""
    if "happy tears" in desc or "crying happily" in desc:
        return "happy tears, crying, smile, open mouth, "
    return "".join(f"{tags}, " for word, tags in FEELINGS.items() if re.search(word, desc))[:110].rsplit(",", 1)[0] + ", " \
        if any(re.search(w, desc) for w in FEELINGS) else ""


def prompts_for(panel, story, cfg):
    """Returns the prompt for the whole picture, and one per character when there are two."""
    people = [story.characters[c] for c in panel.cast]
    style = cfg["art_style"]
    if not people:
        return f"{panel.desc}, {cfg['art_scenery_style'] if 'no humans' in panel.desc else style}", []

    def looks(p, dressed):                     # clothes named in the panel win over the usual outfit
        return p.look if dressed or not p.outfit else f"{p.look}, {p.outfit}"

    if len(people) == 1:
        p = people[0]
        tags = looks(p, CLOTHES.search(panel.desc)).split(", ")
        # sex, age and hair first, so that they are never drowned out by the scene
        return f"{tags[0]}, solo, {', '.join(tags[1:4])}, {feeling(panel.desc)}{panel.desc}, {', '.join(tags[4:])}, {style}", []
    count = {}
    for p in people:
        tag = p.look.split(", ")[0]
        count[tag] = count.get(tag, 0) + 1
    tags = ", ".join(t if n == 1 else f"{n}{t[1:]}s" for t, n in count.items())
    # "yan=white dress" in a description belongs to that person alone
    own = {c: [x.split("=", 1)[1] for x in panel.desc.split(", ") if x.startswith(c + "=")] for c in panel.cast}
    shared = ", ".join(x for x in panel.desc.split(", ") if "=" not in x)
    sides = []
    facing = "" if "looking at viewer" in panel.desc else "from side, looking at another, "
    for p in people[:2]:
        who, rest = (p.look + ", " + ", ".join(own[p.id]) if own[p.id] else looks(p, False)).split(", ", 1)
        sides.append(f"{who}, solo, {rest}, upper body, {feeling(shared)}{facing}{shared}, {style}")
    return f"{tags}, {shared}, {style}", sides


def avoid_for(panel, story):
    """Extra things to keep out: people in scenery, youth in old characters."""
    if "no humans" in panel.desc:
        return "1girl, 1boy, person, face, portrait, "
    if len(panel.cast) == 1 and "elderly" in story.characters[panel.cast[0]].look:
        return "young, teenager, 1girl, smooth skin, large eyes, long hair, multiple people, group, "
    return ""


def path_for(i, panel, story, cfg, folder):
    seed = cfg.get("seed", 1) * 1000 + i + 5000 * cfg.get("redraw", {}).get(str(i), 0)
    key = hashlib.sha1(repr((VERSION, prompts_for(panel, story, cfg), seed, sorted(
        (k, v) for k, v in cfg.items() if k.startswith("art_")))).encode()).hexdigest()[:12]
    return Path(folder) / f"{i:03d}_{key}.jpg", seed


def _load(cfg):
    global _kit
    if _kit is None:
        import torch
        from diffusers import LCMScheduler, StableDiffusionPipeline
        gpu = torch.cuda.is_available()
        info = Path("/proc/cpuinfo")                           # half precision is very slow on processors without support
        quick = info.exists() and "bf16" in info.read_text()
        pipe = StableDiffusionPipeline.from_pretrained(
            cfg["art_model"], torch_dtype=torch.float16 if gpu else torch.bfloat16 if quick else torch.float32,
            safety_checker=None)
        # the speed-up stays a separate layer: merged into low-precision weights it would be rounded away
        pipe.load_lora_weights(cfg["art_speed_lora"], weight_name=cfg["art_speed_file"])
        pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
        pipe.to("cuda" if gpu else "cpu")
        pipe.unet.to(memory_format=torch.channels_last)
        pipe.vae.to(memory_format=torch.channels_last)
        _kit = pipe
    return _kit


def _encode(pipe, text):
    ids = pipe.tokenizer(text, padding="max_length", max_length=77, truncation=True, return_tensors="pt").input_ids
    return pipe.text_encoder(ids.to(pipe.device))[0]


def _denoise(pipe, latents, timesteps, embeds, negative, guidance, guided_steps, gen):
    """One pass of the sampler. embeds is [whole] or [whole, left person, right person]."""
    import torch
    width = latents.shape[-1]
    half = (width * 9 // 16 + 7) // 8 * 8                      # the two halves overlap a little
    ramp = torch.linspace(0, 1, width, device=latents.device)
    right = ((ramp - 0.5) / 0.08 + 0.5).clamp(0, 1)            # soft seam down the middle

    def unet(x, t, cond):
        return pipe.unet(x.repeat(len(cond), 1, 1, 1).to(pipe.unet.dtype), t,
                         encoder_hidden_states=torch.cat(cond)).sample.float()

    def predict(x, t, person, guided):
        out = unet(x, t, [person] + ([negative] if guided else []))
        return out[-1:] + guidance * (out[:1] - out[-1:]) if guided else out

    for k, t in enumerate(timesteps):
        guided = k < guided_steps
        if len(embeds) == 1:
            eps = predict(latents, t, embeds[0], guided)
        elif guided:                                           # each half starts as its own picture of one person
            eps = torch.zeros_like(latents)
            eps[..., :half] += predict(latents[..., :half], t, embeds[1], True) * (1 - right[:half])
            eps[..., -half:] += predict(latents[..., -half:], t, embeds[2], True) * right[-half:]
        else:                                                  # then both are finished together
            whole, a, b = unet(latents, t, embeds).chunk(3)
            eps = 0.2 * whole + 0.8 * (a * (1 - right) + b * right)
        latents = pipe.scheduler.step(eps, t, latents, generator=gen).prev_sample
    return latents


def paint(whole, sides, cfg, seed, avoid=""):
    import torch
    import torch.nn.functional as F
    pipe = _load(cfg)
    dev, gen = pipe.device, torch.Generator("cpu").manual_seed(seed)
    embeds = [_encode(pipe, p) for p in [whole, *sides]]
    negative = _encode(pipe, avoid + cfg["art_negative"])
    w, h = cfg["art_size"]
    big_w, big_h = cfg["art_final_size"]
    pipe.scheduler.set_timesteps(cfg["art_steps"], device=dev)
    x = torch.randn((1, 4, h // 8, w // 8), generator=gen).to(dev)
    x = _denoise(pipe, x, pipe.scheduler.timesteps, embeds, negative, cfg["art_guidance"], cfg["art_guided_steps"], gen)
    x = F.interpolate(x, size=(big_h // 8, big_w // 8), mode="bicubic")
    pipe.scheduler.set_timesteps(cfg["art_final_steps"], device=dev, strength=cfg["art_final_strength"])
    steps = pipe.scheduler.timesteps
    x = pipe.scheduler.add_noise(x, torch.randn(x.shape, generator=gen).to(dev), steps[:1])
    x = _denoise(pipe, x, steps, embeds, negative, 1.0, 0, gen)
    img = pipe.vae.decode((x / pipe.vae.config.scaling_factor).to(pipe.vae.dtype)).sample.float()
    return pipe.image_processor.postprocess(img)[0]


def draw(story, cfg, folder, only=None, log=print):
    """Draws every missing panel. Safe to stop and run again."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [(i, p, *path_for(i, p, story, cfg, folder)) for i, p in enumerate(story.panels)]
    todo = [j for j in jobs if not j[2].exists() and (only is None or j[0] in only)]
    log(f"panels: {sum(j[2].exists() for j in jobs)} ready, {len(todo)} to draw")
    for n, (i, p, path, seed) in enumerate(todo, 1):
        import torch
        t = time.time()
        with torch.inference_mode():
            im = paint(*prompts_for(p, story, cfg), cfg, seed, avoid_for(p, story))
        big = im.resize((2240, 2240 * im.height // im.width), Image.LANCZOS)
        tmp = path.with_suffix(".part")
        big.save(tmp, "JPEG", quality=93)
        tmp.rename(path)
        log(f"  panel {i} drawn in {time.time() - t:.0f}s ({n}/{len(todo)})")
    return [j[2] for j in jobs]
