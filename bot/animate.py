"""Turns the drawings into short moving shots with a free video model (Wan 2.2 5B Turbo, Apache 2.0).

Every picture gives two shots: "a" starts from the whole picture, "b" from a close-up of it. Uses a graphics card
when there is one, else the plain processor (about 4 minutes a shot). The random noise is always made on the processor,
so both start from the same noise. Safe to stop: finished shots are kept and skipped next time.
"""
import re
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .sharpen import sharpen

W, H, FRAMES, STEPS = 1280, 704, 25, 4                         # smaller sizes look blurry and smear when people move
FPS = 10                                                       # new drawings a second, like TV anime
PARTS = "FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers"      # text encoder, picture encoder and settings
WEIGHTS = "hum-ma/Wan2.2-TI2V-5B-Turbo-GGUF", "Wan2_2-TI2V-5B-Turbo-Q8_0.gguf"
DECODER = Path(__file__).parent.parent / "assets" / "taew2_2.pth"          # small, fast decoder (MIT, madebyollin/taehv)

HIDDEN = r"(cover|hand over|hiding).*(face|mouth)|(face|mouth).*cover"       # a hidden mouth must not talk
MOVES = [                                                      # what people do, by the words in the picture's description
    (r"asleep|sleeping|soul", "breathes slowly in sleep, shoulders gently rising and falling, hair slipping a little"),
    (r"slipping|falling backwards", "loses balance and tips backwards, arms waving, hair flying"),
    (r"running", "runs forward, arms swinging, hair and clothes flying behind"),
    (r"walking", "walks forward slowly, hair and clothes swaying with each step"),
    (r"laugh|giggl|cheering|overjoyed", "laughs softly, shoulders shaking a little, hair swaying"),
    (r"happy tears|crying happily", "smiles while tears roll down the cheeks, blinking slowly, hair moving in the breeze"),
    (r"cry|tears|teary", "blinks slowly as tears roll down the cheeks, head lowering a little"),
    (r"shock|stunned|panick|terrified|jaw dropped|horror|wide eyes|surprised|gasp", "leans back a little in shock, blinks once, hair swaying"),
    (r"angry|furious|glare|cold|intense|threatening", "narrows the eyes and turns the head slightly, hair swaying"),
    (r"blush|shy|embarrass|pout", "glances aside, then back, blinking, lips pressed together, hair swaying"),
    (r"\beating", "chews happily, cheeks moving, then smiles"),
    (r"typing|writing|working|cooking|washing|repairing", "keeps working with both hands, glancing down and up"),
    (r"smirk|sly|smug|sinister|sneer|arrogant|triumphant", "slowly tilts the head with a faint smirk, hair swaying"),
    (r"nervous|sweating|worried|hesitat|desperate|sad|lonely|tired", "lowers the eyes, breathes in, then looks up with worry"),
    (r"smile|smiling|cheerful|grin|excited", "keeps smiling, nods gently and blinks, hair swaying"),
]
THINGS = [
    (r"\brain|storm", "rain falls steadily and lights flicker"), (r"noodle|ramen|soup|dumpling|bento|steam", "steam rises slowly"),
    (r"cat\b", "the cat breathes, its ears and tail twitch"), (r"ocean|\bsea\b|beach", "waves roll in and clouds drift"),
    (r"petal|flower|\brose|wedding", "petals drift down and leaves sway"), (r"lantern|candle|chandelier", "lights flicker softly and shadows move"),
    (r"elevator doors", "the elevator doors slide shut"), (r"coffee", "coffee drips and spreads over the paper"),
    (r"car\b", "the car drives forward through the spray"), (r"crowd|workers|businessmen|girls|boys", "people talk, turn their heads and move their hands"),
]


def who(person):
    """'The woman with pink hair' from a character's look."""
    kind = "old woman" if "old woman" in person.look else ("woman" if "girl" in person.look else "man")
    hair = re.search(r"[\w ]*\b(?:black|white|pink|brown|blonde|red|grey|silver|orange) hair\b", person.look)
    return f"the {kind} with {hair.group(0).strip()}" if hair else f"the {kind}"


def motion(panel, story, close):
    """What should happen in a shot, in plain words for the video model."""
    people = [story.characters[c] for c in panel.cast]
    move = next((m for w, m in MOVES if re.search(w, panel.desc)), "blinks and turns the head slightly, hair swaying")
    if people:
        first = who(people[0]).capitalize()
        if re.search(HIDDEN, panel.desc):
            act = "keeps the hand still over the face, shoulders shaking a little, blinking, hair swaying"
        elif close and re.search(r"\beating", panel.desc):
            act = "chews happily, cheeks moving, blinking"
        elif close:
            asleep = re.search(r"asleep|sleeping", panel.desc)
            act = "breathes slowly, hair stirring" if asleep else "blinks slowly, the eyes shift a little, hair swaying gently"
        else:
            act = move
        speaks = any(l.speaker == panel.cast[0] and not l.thought for l in panel.lines)
        if speaks and not re.search(HIDDEN, panel.desc):
            act += ", talking calmly with small mouth movements"
        elif not re.search(r"laugh|giggl|\beating", panel.desc):
            act += ", not talking, the mouth stays as it is"
        text = f"{first} {act}. The face keeps the same expression."
        if len(people) > 1:
            text += f" {who(people[1]).capitalize()} blinks and shifts the eyes."
    else:
        text = next((m for w, m in THINGS if re.search(w, panel.desc)),
                    "talks and moves the hands" if re.search(r"\d(boy|girl)", panel.desc) else "light shifts slowly and dust drifts in the air")
        text = text[0].upper() + text[1:] + "."
    place = ", ".join(x for x in panel.desc.split(", ") if "=" not in x and x not in ("no humans", "close-up"))
    return f"Anime scene, clean TV animation. {text} {place}. Slow, small, natural movements, static camera."


def first_frame(picture, close, faces):
    """The picture, or a close-up around a face, at the video model's size."""
    im = Image.open(picture).convert("RGB")
    w, h = im.size
    cw = min(w, h * W / H)
    cx, cy = w / 2, h / 2
    if close:
        x, y, s = faces[0] if faces else (0.5, 0.42, 0.45)
        cw *= float(np.clip(1.75 * s, 0.52, 0.72))
        cx, cy = x * w, (y + 0.05) * h
    ch = cw * H / W
    x0, y0 = min(max(cx - cw / 2, 0), w - cw), min(max(cy - ch / 2, 0), h - ch)
    return im.crop((round(x0), round(y0), round(x0 + cw), round(y0 + ch))).resize((W, H), Image.LANCZOS)


def jobs_for(story, pictures, folder):
    """(name, panel, picture, close, file) for every shot. Scenery gets one shot, people two."""
    out = []
    for i, p in enumerate(story.panels):
        for tag in "ab" if p.cast else "a":
            out.append((f"{i:03d}{tag}", p, Path(pictures[i]), tag == "b", Path(folder) / f"{Path(pictures[i]).stem}_{tag}.mp4"))
    return out


def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def _free():
    """Gives a finished model's memory back to the graphics card."""
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _parts():
    from huggingface_hub import snapshot_download
    return snapshot_download(PARTS, allow_patterns=["text_encoder/*", "tokenizer/*", "vae/*", "transformer/config.json"])


def prepare(story, jobs, work, log=print):
    """Step 1: reads the texts and first frames once, so that the big models never share the memory."""
    import torch
    todo = [j for j in jobs if not (work / f"{j[0]}_{j[4].stem[4:]}.pt").exists() and not j[4].exists()]
    if not todo:
        return
    from diffusers import AutoencoderKLWan
    from transformers import AutoTokenizer, UMT5EncoderModel
    from . import render
    src, dev = _parts(), device()
    with torch.inference_mode():
        words, coder = AutoTokenizer.from_pretrained(src + "/tokenizer"), UMT5EncoderModel.from_pretrained(
            src + "/text_encoder", torch_dtype=torch.bfloat16).to(dev)
        texts = {}
        for name, p, _, close, _ in todo:
            ids = words(motion(p, story, close), return_tensors="pt", max_length=200, truncation=True)
            texts[name] = coder(ids.input_ids.to(dev), ids.attention_mask.to(dev)).last_hidden_state.half().cpu().clone()
        del coder
        _free()
        log(f"  {len(texts)} texts ready")
        vae = AutoencoderKLWan.from_pretrained(src + "/vae", torch_dtype=torch.bfloat16).to(dev)
        mean, std = (torch.tensor(v).view(1, -1, 1, 1, 1) for v in (vae.config.latents_mean, vae.config.latents_std))
        for name, p, picture, close, out in todo:
            faces = render.find_faces(np.asarray(Image.open(picture).convert("RGB")), len(p.cast)) if close else []
            x = torch.tensor(np.asarray(first_frame(picture, close, faces))).permute(2, 0, 1)[None, :, None].float() / 127.5 - 1
            still = (vae.encode(x.to(dev, torch.bfloat16)).latent_dist.mode().float().cpu() - mean) / std
            torch.save({"text": texts[name], "still": still}, work / f"{name}_{out.stem[4:]}.pt")
        del vae
        _free()
    log("  first frames ready")


def _model(work):
    """The video model in 16 bit, unpacked once so that it can be read straight from the disk."""
    import torch
    from diffusers import GGUFQuantizationConfig, WanTransformer3DModel
    place = work / "model"
    if not (place / "config.json").exists():
        from huggingface_hub import hf_hub_download
        from safetensors.torch import save_file
        config = _parts() + "/transformer/config.json"
        m = WanTransformer3DModel.from_single_file(
            hf_hub_download(*WEIGHTS), config=str(Path(config).parent.parent), subfolder="transformer",
            quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16), torch_dtype=torch.bfloat16)
        m.dequantize()
        m.to(torch.bfloat16)
        place.mkdir(parents=True, exist_ok=True)
        save_file({k: v.contiguous() for k, v in m.state_dict().items()}, place / "diffusion_pytorch_model.safetensors")
        (place / "config.json").write_text(Path(config).read_text())
        del m
    return WanTransformer3DModel.from_pretrained(place, torch_dtype=torch.bfloat16).to(device()).eval()


def sample(model, still, text, seed):
    """Four steps. After each one the clean guess gets fresh noise, which is how this model was trained."""
    import torch
    gen, dev = torch.Generator().manual_seed(seed), model.device
    n, h, w = (FRAMES - 1) // 4 + 1, H // 16, W // 16
    x = torch.randn(1, 48, n, h, w, generator=gen)
    moving = torch.ones(1, 1, n, h, w)
    moving[:, :, 0] = 0
    pad = torch.zeros(1, 512, text.shape[-1])
    pad[:, :text.shape[1]] = text.float()
    sigmas = [5 * s / (1 + 4 * s) for s in (1 - i / STEPS for i in range(STEPS))] + [0.0]
    for now, after in zip(sigmas, sigmas[1:]):
        y = (1 - moving) * still + moving * x
        t = (moving[0, 0, :, ::2, ::2] * now * 1000).flatten()[None]
        flow = model(hidden_states=y.to(dev, torch.bfloat16), timestep=t.to(dev), encoder_hidden_states=pad.to(dev, torch.bfloat16),
                     return_dict=False)[0].float().cpu()
        clean = y - now * flow
        x = (1 - after) * clean + (after * torch.randn(x.shape, generator=gen) if after else 0)
    return (1 - moving) * still + moving * x


def save_clip(frames, path):
    """Full HD, with the outlines redrawn crisply."""
    frames = [sharpen(f) for f in frames]
    h, w = frames[0].shape[:2]
    tmp = path.with_suffix(".part.mp4")
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS),
                           "-i", "-", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv444p", str(tmp)], stdin=subprocess.PIPE)
    for f in frames:
        ff.stdin.write(f.tobytes())
    ff.stdin.close()
    if ff.wait():
        raise RuntimeError("ffmpeg failed")
    tmp.rename(path)


def load_clip(path):
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            return out
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))


def animate(story, pictures, folder, work, seed=1, only=None, again=None, log=print):
    """Makes every missing shot. Safe to stop and run again. again={"010a": 1} gives a deleted shot another try."""
    import torch
    from .taehv import TAEHV
    folder, work = Path(folder), Path(work)
    folder.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    jobs = jobs_for(story, pictures, folder)
    todo = [j for j in jobs if not j[4].exists() and (only is None or j[0] in only)]
    log(f"shots: {sum(j[4].exists() for j in jobs)} ready, {len(todo)} to animate")
    if not todo:
        return
    prepare(story, todo, work, log)
    model = _model(work)
    tiny = TAEHV(str(DECODER)).float().to(device()).eval()
    with torch.inference_mode():
        for n, (name, _, _, _, out) in enumerate(todo, 1):
            t = time.time()
            ready = work / f"{name}_{out.stem[4:]}.pt"
            d = torch.load(ready)
            z = sample(model, d["still"], d["text"], (seed + (again or {}).get(name, 0)) * 1000 + int(name[:3]) * 2 + (name[3] == "b"))
            v = tiny.decode_video(z.transpose(1, 2).to(device()), parallel=False, show_progress_bar=False)[0].cpu()
            save_clip((v.permute(0, 2, 3, 1) * 255).round().byte().numpy(), out)
            ready.unlink()
            log(f"  shot {name} animated in {time.time() - t:.0f}s ({n}/{len(todo)})")
