"""Draws one TV-anime style picture per panel with a free model (Animagine XL 4.0), on GPU or CPU.

When two characters share a panel each one gets their own half of the prompt, so their hair and clothes
do not get mixed up.
"""
import hashlib
import re
import time
from pathlib import Path
from PIL import Image

_kit = None
VERSION = 9          # raise when the drawing method changes, so old pictures are redrawn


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
    return "".join(f"{tags}, " for word, tags in FEELINGS.items() if re.search(word, desc))[:70].rsplit(",", 1)[0] + ", " \
        if any(re.search(w, desc) for w in FEELINGS) else ""


def prompts_for(panel, story, cfg):
    """Returns the prompt for the whole picture, and one per character when there are two."""
    people = [story.characters[c] for c in panel.cast]
    head, tail = cfg["art_style"], cfg["art_quality"]
    if not people:
        return f"{panel.desc}, {head}, {cfg['art_scenery_style']}, {tail}" if "no humans" in panel.desc \
            else f"{head}, {panel.desc}, {tail}", []

    def looks(p, dressed):                     # clothes named in the panel win over the usual outfit
        return p.look if dressed or not p.outfit else f"{p.look}, {p.outfit}"

    if len(people) == 1:
        p = people[0]
        return (f"{p.look}, solo, {head}, {tail}, {feeling(panel.desc)}{panel.desc}"
                + ("" if CLOTHES.search(panel.desc) or not p.outfit else f", {p.outfit}")), []
    count = {}
    for p in people:
        tag = p.look.split(", ")[0]
        count[tag] = count.get(tag, 0) + 1
    tags = ", ".join(t if n == 1 else f"{n}{t[1:]}s" for t, n in count.items())
    # "yan=white dress" in a description belongs to that person alone
    own = {c: [x.split("=", 1)[1] for x in panel.desc.split(", ") if x.startswith(c + "=")] for c in panel.cast}
    shared = ", ".join(x for x in panel.desc.split(", ") if "=" not in x)
    facing = "" if "looking at viewer" in panel.desc else "from side, looking at another, "
    sides = [f"{p.look + ', ' + ', '.join(own[p.id]) if own[p.id] else looks(p, False)}, solo, {head}, {tail}, upper body, "
             f"{feeling(shared)}{facing}{shared}" for p in people[:2]]
    return f"{tags}, {head}, {tail}, {shared}", sides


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
        from diffusers import DPMSolverMultistepScheduler, StableDiffusionXLPipeline
        gpu = torch.cuda.is_available()
        info = Path("/proc/cpuinfo")                           # half precision is very slow on processors without support
        quick = info.exists() and "bf16" in info.read_text()
        pipe = StableDiffusionXLPipeline.from_pretrained(
            cfg["art_model"], torch_dtype=torch.float16 if gpu else torch.bfloat16 if quick else
            {"unet": torch.float32, "vae": torch.float32, "default": torch.bfloat16})       # all in 32 bit would not fit in 16 GB
        # good after 10 steps, so no speed-up layer is needed (the best ones do not allow videos that earn money)
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config, use_karras_sigmas=True, algorithm_type="dpmsolver++")
        pipe.to("cuda" if gpu else "cpu")
        if gpu:
            pipe.vae.to(torch.float32)                         # this decoder overflows in fp16
        pipe.unet.to(memory_format=torch.channels_last)
        pipe.vae.to(memory_format=torch.channels_last)
        _kit = pipe
    return _kit


def _encode(pipe, text):
    words, _, pooled, _ = pipe.encode_prompt(text, device=pipe.device, num_images_per_prompt=1,
                                             do_classifier_free_guidance=False)
    return words.to(pipe.unet.dtype), pooled.to(pipe.unet.dtype)


def _unet(pipe, x, t, cond):
    import torch
    h, w = x.shape[-2] * 8, x.shape[-1] * 8
    size = torch.tensor([[h, w, 0, 0, h, w]] * len(cond), dtype=pipe.unet.dtype, device=x.device)
    if x.shape[0] == 1:
        x = x.repeat(len(cond), 1, 1, 1)
    return pipe.unet(x.to(pipe.unet.dtype), t, encoder_hidden_states=torch.cat([c[0] for c in cond]), added_cond_kwargs={
        "text_embeds": torch.cat([c[1] for c in cond]), "time_ids": size}).sample.float()


def _decode(pipe, x):
    img = pipe.vae.decode((x / pipe.vae.config.scaling_factor).to(pipe.vae.dtype)).sample.float()
    return pipe.image_processor.postprocess(img)


def paint(whole, sides, cfg, seed, avoid=""):
    import torch
    pipe = _load(cfg)
    dev, gen = pipe.device, torch.Generator("cpu").manual_seed(seed)
    embeds = [_encode(pipe, p) for p in [whole, *sides]]
    negative = _encode(pipe, avoid + cfg["art_negative"])
    w, h = (v // 8 for v in cfg["art_size"])
    pipe.scheduler.set_timesteps(cfg["art_steps"], device=dev)
    x = torch.randn((1, 4, h, w), generator=gen).to(dev) * pipe.scheduler.init_noise_sigma
    half = (w * 9 // 16 + 7) // 8 * 8                          # the two halves overlap a little
    right = ((torch.linspace(0, 1, w, device=dev) - 0.5) / 0.08 + 0.5).clamp(0, 1)      # soft seam down the middle
    guidance = cfg["art_guidance"]

    def guided(part, t, person):
        want, not_want = _unet(pipe, part, t, [person, negative]).chunk(2)
        return not_want + guidance * (want - not_want)

    for k, t in enumerate(pipe.scheduler.timesteps):
        noisy, x = x, pipe.scheduler.scale_model_input(x, t)
        first = k < cfg["art_guided_steps"]
        if len(embeds) == 1:
            eps = guided(x, t, embeds[0]) if first else _unet(pipe, x, t, embeds)
        elif first:                                            # each half starts as its own picture of one person
            eps = torch.zeros_like(x)
            eps[..., :half] += guided(x[..., :half], t, embeds[1]) * (1 - right[:half])
            eps[..., -half:] += guided(x[..., -half:], t, embeds[2]) * right[-half:]
        else:                                                  # then both are finished together
            everyone, a, b = _unet(pipe, x, t, embeds).chunk(3)
            eps = 0.2 * everyone + 0.8 * (a * (1 - right) + b * right)
        x = pipe.scheduler.step(eps, t, noisy, generator=gen).prev_sample
    return _decode(pipe, x)[0]


FINE = "anime screencap, soft shading, thin lineart, detailed eyes, masterpiece, high score"
FINE_NEGATIVE = ("thick outlines, bold lines, rough lineart, sketch, bad eyes, asymmetrical eyes, blurry, dark skin, tan, lowres, worst quality, "
                 "low quality, bad anatomy, bad hands, extra fingers, text, watermark, border, nsfw, cleavage")
FINE_VERSION = 1     # raise when the second pass changes


def fine_prompts(panel, story, face=None):
    """One prompt, or one per half when two people share the picture. face: only that person's close-up."""
    people = [story.characters[c] for c in panel.cast]
    if face is not None:
        return [f"{people[face].look}, solo, close-up, portrait, {FINE}, {feeling(panel.desc)}"]
    if not people:
        return [f"{panel.desc}, {FINE}, scenery, soft lighting"]
    shared = ", ".join(x for x in panel.desc.split(", ") if "=" not in x)
    out = []
    for p in people[:2]:
        own = ", ".join(x.split("=", 1)[1] for x in panel.desc.split(", ") if x.startswith(p.id + "="))
        clothes = own or ("" if len(people) == 1 and CLOTHES.search(panel.desc) else p.outfit)
        out.append(f"{p.look}, solo, {FINE}, {feeling(shared)}{shared}, {clothes}")
    return out


def repaint(im, prompts, avoid, cfg, size, strength, seed, steps=14, guidance=4.5):
    """Paints over a picture: strength 0 keeps it, 1 makes a new one."""
    import numpy as np
    import torch
    pipe = _load(cfg)
    im = im.convert("RGB").resize(size, Image.LANCZOS)
    cond = [_encode(pipe, p) for p in prompts] + [_encode(pipe, avoid + FINE_NEGATIVE)]
    pixels = torch.tensor(np.asarray(im)).permute(2, 0, 1)[None].float() / 127.5 - 1
    z = pipe.vae.encode(pixels.to(pipe.vae.device, pipe.vae.dtype)).latent_dist.mode().float() * pipe.vae.config.scaling_factor
    right = ((torch.linspace(0, 1, z.shape[-1], device=z.device) - 0.5) / 0.08 + 0.5).clamp(0, 1)
    pipe.scheduler.set_timesteps(steps, device=z.device)
    skip = steps - round(steps * strength)
    pipe.scheduler.set_begin_index(skip)
    gen = torch.Generator("cpu").manual_seed(seed)
    times = pipe.scheduler.timesteps[skip:]
    x = pipe.scheduler.add_noise(z, torch.randn(z.shape, generator=gen).to(z), times[:1])
    for t in times:
        *want, not_want = _unet(pipe, pipe.scheduler.scale_model_input(x, t), t, cond).chunk(len(cond))
        good = want[0] if len(want) == 1 else want[0] * (1 - right) + want[1] * right
        x = pipe.scheduler.step(not_want + guidance * (good - not_want), t, x, generator=gen).prev_sample
    return _decode(pipe, x)[0]


def refine(im, panel, story, cfg, seed):
    """Second pass: thin lines and soft light over the whole picture, then every face once more from close by."""
    import numpy as np
    from PIL import ImageDraw, ImageFilter
    from .render import find_faces
    avoid = avoid_for(panel, story)
    im = repaint(im, fine_prompts(panel, story), avoid, cfg, (1344, 768), 0.7 if len(panel.cast) == 1 else 0.55, seed)
    faces = find_faces(np.asarray(im), len(panel.cast))[:len(panel.cast)] if panel.cast else []
    for n, (x, y, s) in enumerate(sorted(faces)):              # people are listed from left to right
        if len(faces) < len(panel.cast):
            n = 0 if x < 0.5 else len(panel.cast) - 1
        h = min(max(130, s * im.width * 0.95), im.height / 2)
        cx, cy = min(max(x * im.width, h), im.width - h), min(max(y * im.height, h), im.height - h)
        box = tuple(round(v) for v in (cx - h, cy - h, cx + h, cy + h))
        size = box[2] - box[0]
        face = repaint(im.crop((box[0], box[1], box[0] + size, box[1] + size)), fine_prompts(panel, story, n), avoid, cfg,
                       (832, 832), 0.45, seed).resize((size, size), Image.LANCZOS)
        edge, mask = size // 8, Image.new("L", (size, size), 0)
        ImageDraw.Draw(mask).rectangle((edge, edge, size - edge, size - edge), fill=255)
        im.paste(face, box[:2], mask.filter(ImageFilter.GaussianBlur(edge / 2.2)))
    return im


def fine_path(base, panel, story, cfg):
    again = cfg.get("repaint", {}).get(base.name[:3].lstrip("0") or "0", 0)
    key = hashlib.sha1(repr((FINE_VERSION, base.name, fine_prompts(panel, story), again)).encode()).hexdigest()[:12]
    return base.parent / "fine" / f"{base.name[:3]}_{key}.jpg"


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
    return refine_all(story, cfg, [j[2] for j in jobs], only, log)


def refine_all(story, cfg, bases, only=None, log=print):
    fine = [fine_path(b, p, story, cfg) for b, p in zip(bases, story.panels)]
    todo = [i for i, f in enumerate(fine) if not f.exists() and (only is None or i in only)]
    log(f"second pass: {len(todo)} pictures to repaint")
    for n, i in enumerate(todo, 1):
        import torch
        t = time.time()
        fine[i].parent.mkdir(exist_ok=True)
        with torch.inference_mode():
            im = refine(Image.open(bases[i]), story.panels[i], story, cfg, 1000 + i + 5000 * cfg.get("repaint", {}).get(str(i), 0))
        tmp = fine[i].with_suffix(".part")
        im.save(tmp, "JPEG", quality=95)
        tmp.rename(fine[i])
        log(f"  panel {i} repainted in {time.time() - t:.0f}s ({n}/{len(todo)})")
    return fine
