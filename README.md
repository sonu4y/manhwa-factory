# Manhwa video bot

Turns a story file into a finished 40 to 60 minute manhwa-style video: a male narrator telling the story as "I",
a voice for every other character, TV-anime shots in which the characters really move, two-line captions and background music.
Everything is free. It can run on your own machine, or by itself on GitHub, where it also uploads to YouTube.
The GitHub version makes still pictures with a moving camera: GitHub has no free graphics card for the animating.

## Run by itself on a schedule

`.github/workflows/make-video.yml` writes a new story, draws it, makes the video and uploads it. Nothing runs until both keys
are in the repository under Settings > Secrets and variables > Actions > New repository secret:

| Name | Value |
|---|---|
| `YT_TOKEN_JSON` | the whole text of `youtube_sign_in.json` (see below) |
| `GEMINI_API_KEY` | a free key from https://aistudio.google.com/apikey |

**Get the YouTube sign-in (once, on a computer).** A plain YouTube API key cannot upload, so the bot needs a sign-in.

1. Put the `client_secret.json` of a Google Cloud "Desktop app" OAuth client next to `get_youtube_sign_in.py`. The project needs
   "YouTube Data API v3" switched on. One client can serve several channels.
2. Run `py get_youtube_sign_in.py`, pick the account and the channel, tick every box and press Allow.
3. Check the channel name it prints, then copy the text of `youtube_sign_in.json` into the secret. Never commit that file.

In Google Cloud > Google Auth Platform > Audience, the app must be "In production" or of the "Personal" type. In "Testing" the
sign-in stops working after 7 days.

**Test:** Actions > Make a video > Run workflow. Manual runs upload as private unless you choose otherwise. Scheduled runs use
`privacy` in `config.json`.

**Change the time:** edit the `cron` line in the workflow (UTC; IST is 5:30 ahead). **Choose the stories:** add lines to
`ideas.txt`. When none are left, the bot invents its own. `history.json` keeps it from repeating itself.

## Set up on your own machine (once)

1. Install Python 3.11 or newer and ffmpeg.
2. In this folder: `pip install -r requirements.txt`

The first run downloads the art model, the animation model and the voices (tens of GB).

## Make a video

    python make_video.py stories/ep02_voiced.txt

The video lands in `videos/`, with a list of chapter times next to it. You can stop and start again: finished drawings and
recordings are kept in `work/`. Each picture is drawn and then painted over once more for thin lines and good faces, about 3 minutes a picture on a new processor without a graphics card, and a few seconds with one.

Each picture then becomes one or two moving shots (`bot/animate.py`), about 480 for a 40 minute video. Without a graphics card that is
just under 4 minutes a shot on a new 4-core processor with 16 GB of memory. Finished shots are kept too.

Useful extras:

- `--seconds 60` renders only the first minute. Add `--start 600` to begin ten minutes in.
- `--still` skips the animating and moves the camera over the drawings instead.
- `--draft` uses plain cards in place of drawings, to check the story and timing quickly.
- `--idea "a chef who can taste lies"` writes a new story first. It needs a free Gemini key in `GEMINI_API_KEY`.

## Story format

    # Title
    @mo | Lin Mo | - | 1boy, messy black hair, brown eyes | white shirt, grey jacket     id, name, voice, look, usual outfit
    @say | Qiao | Chyow                                                                  how to pronounce a name

    ## Chapter 1: The Interview | calm            mood of the music: calm, tense or sad
    [mo | running in heavy rain, city street]     one picture: who is in it, then a short description
    N: I was running late for an interview.       the narrator
    yan: You are late.                            another character, in the voice from the @ line (add :0.9 to slow it down)

A character whose look contains "holographic" is a game-like system: its lines show in a glowing blue window, and "Ding." plays a bell.

Clothes named in a picture replace the usual outfit. Leave the part before | empty and add "no humans" for scenery.

## Change the look (config.json)

- `assets/logo.png` is the round channel logo in the top right corner. `show_logo`: true or false. `logo_ring_color`: its ring.
- `watermark_text` is the faint name in the middle of the picture (empty turns it off), `watermark_opacity` its strength.
- `cut_seconds`: how often the shot changes. `narrator_voice` and `speed`: the voice (am_michael, am_puck, am_fenrir).
- `redraw`: `{"41": 1}` draws panel 41 again differently, `repaint` keeps the picture and only redoes its second pass. Raise the number to try once more.

## Licences

Art model Animagine XL 4.0 (OpenRAIL++), animation model Wan 2.2 TI2V 5B Turbo (Apache 2.0) with the small decoder from
madebyollin/taehv (MIT), Real-ESRGAN anime sharpener (BSD 3-Clause), Depth Anything V2 Small (Apache 2.0),
Kokoro voices (Apache 2.0), Montserrat font (OFL). The music is generated by the bot.
