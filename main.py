import asyncio, datetime as dt, json, os, re, subprocess, textwrap, time
from pathlib import Path

import edge_tts
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
import numpy as np
import pandas as pd
import requests

FPS = 24
VOICE = "en-IN-PrabhatNeural"
MODEL = "gemini-3.5-flash-lite"
IG = "https://graph.instagram.com/v26.0"
POST = os.getenv("POST", "false") == "true"


def sma(c, n):
    return c.rolling(n).mean()


def ema(c, n):
    return c.ewm(span=n, adjust=False).mean()


def rsi(c, n=14):
    change = c.diff()
    up = change.clip(lower=0).ewm(alpha=1 / n).mean()
    down = (-change.clip(upper=0)).ewm(alpha=1 / n).mean()
    return 100 - 100 / (1 + up / down)


def zscore(c, n=20):
    return (c - sma(c, n)) / c.rolling(n).std()


def macd_gap(c):
    line = ema(c, 12) - ema(c, 26)
    return line - ema(line, 9)


def channel_high(c, n):
    return c.shift(1).rolling(n).max()


def channel_low(c, n):
    return c.shift(1).rolling(n).min()


# name, rule, function that returns (enter, exit)
STRATEGIES = [
    ("SMA Crossover", "Enter when the 20 average crosses above the 50 average, exit when it crosses below",
     lambda c: (sma(c, 20) > sma(c, 50), sma(c, 20) < sma(c, 50))),
    ("9/21 EMA Crossover", "Enter when the 9 EMA is above the 21 EMA, exit when below",
     lambda c: (ema(c, 9) > ema(c, 21), ema(c, 9) < ema(c, 21))),
    ("Golden Cross", "Enter when the 50 average is above the 200 average, exit when below",
     lambda c: (sma(c, 50) > sma(c, 200), sma(c, 50) < sma(c, 200))),
    ("RSI Oversold", "Enter when 14 RSI is below 30, exit above 55",
     lambda c: (rsi(c) < 30, rsi(c) > 55)),
    ("RSI 2", "Above the 100 average, enter when 2 period RSI is below 10, exit above 70",
     lambda c: ((rsi(c, 2) < 10) & (c > sma(c, 100)), rsi(c, 2) > 70)),
    ("Bollinger Mean Reversion", "Enter below the lower Bollinger band, exit at the middle band",
     lambda c: (zscore(c) < -2, zscore(c) > 0)),
    ("Bollinger Breakout", "Enter above the upper Bollinger band, exit at the middle band",
     lambda c: (zscore(c) > 2, zscore(c) < 0)),
    ("MACD Crossover", "Enter when MACD is above its signal line, exit when below",
     lambda c: (macd_gap(c) > 0, macd_gap(c) < 0)),
    ("Donchian Breakout", "Enter on a 20 bar high, exit on a 10 bar low",
     lambda c: (c > channel_high(c, 20), c < channel_low(c, 10))),
    ("Turtle Trading Breakout", "Enter on a 55 bar high, exit on a 20 bar low",
     lambda c: (c > channel_high(c, 55), c < channel_low(c, 20))),
    ("Time Series Momentum", "Enter when price is higher than 60 bars ago, exit when lower",
     lambda c: (c > c.shift(60), c < c.shift(60))),
    ("Z-Score Reversion", "Enter when price is 1.5 standard deviations below average, exit at average",
     lambda c: (zscore(c, 30) < -1.5, zscore(c, 30) >= 0)),
]


def run(cmd):
    subprocess.run(cmd, check=True)


def pick_strategy():
    day = dt.date.today().toordinal()
    name, rule, func = STRATEGIES[day % len(STRATEGIES)]
    # Made-up prices: waves plus noise, different every day
    rng = np.random.default_rng(day)
    x = np.arange(600)
    close = pd.Series(100 + 12 * np.sin(x / 35) + 5 * np.sin(x / 9)
                      + np.cumsum(rng.normal(0, 0.9, 600)))
    enter, leave = func(close)
    pos = pd.Series(np.nan, index=close.index)
    pos[enter] = 1.0
    pos[leave] = 0.0
    pos = pos.ffill().fillna(0.0)
    return name, rule, close.iloc[200:], pos.iloc[200:]


def write_script(name, rule):
    prompt = f"""Write a 30 second Instagram Reel explaining an existing trading strategy with witty, clean humour.
Strategy: {name}
Rule: {rule}
Exactly 5 scenes: funny hook, the rule in simple words, when it works, when it fails, the lesson.
Each voice line is under 18 words. Each screen line is under 7 words. No emojis.
Education only. No buy or sell advice, no predictions, no promises, no performance numbers.
Return JSON: {{"scenes":[{{"screen":"","voice":""}}],"caption":""}}"""
    banned = r"guarantee|sure.?shot|multibagger|buy now|sell now|price target|tomorrow"
    for attempt in range(3):
        try:
            r = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent",
                headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]},
                json={"contents": [{"parts": [{"text": prompt}]}],
                      "generationConfig": {"responseMimeType": "application/json"}},
                timeout=90)
            r.raise_for_status()
            data = json.loads(r.json()["candidates"][0]["content"]["parts"][0]["text"])
            if len(data["scenes"]) != 5 or re.search(banned, json.dumps(data), re.I):
                raise ValueError("Script failed the safety check")
            return data
        except Exception as e:
            print("Script attempt failed:", e)
            time.sleep(20)
    raise SystemExit("No safe script today, nothing posted")


def make_voice(scenes):
    frames, inputs, filters = [], [], ""
    for i, scene in enumerate(scenes):
        path = f"voice{i}.mp3"
        asyncio.run(edge_tts.Communicate(scene["voice"], VOICE, rate="+8%").save(path))
        seconds = float(subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", path]))
        count = int((seconds + 0.4) * FPS)
        frames.append(count)
        inputs += ["-i", path]
        filters += f"[{i}:a]apad=whole_dur={count / FPS}[a{i}];"
    joined = "".join(f"[a{i}]" for i in range(len(scenes)))
    filters += f"{joined}concat=n={len(scenes)}:v=0:a=1[out]"
    run(["ffmpeg", "-y", *inputs, "-filter_complex", filters, "-map", "[out]", "voice.wav"])
    return frames


def make_video(name, close, pos, scenes, frames, output):
    bg, white, yellow = "#0d1117", "#ffffff", "#ffd60a"
    fig = plt.figure(figsize=(7.2, 12.8), dpi=150, facecolor=bg)
    ax = fig.add_axes([0.06, 0.28, 0.88, 0.40], facecolor=bg)
    fig.text(0.5, 0.89, textwrap.fill(name, 22), color=yellow, size=24, ha="center", weight="bold")
    caption = fig.text(0.5, 0.77, "", color=white, size=27, ha="center", va="center", weight="bold")
    fig.text(0.5, 0.22, "Green = entry    Red = exit", color=white, size=15, ha="center")
    fig.text(0.5, 0.13, "Illustration with made-up prices.\nEducation only. Not investment advice.",
             color="#8b949e", size=12, ha="center")

    change = pos.diff()
    buys, sells = close.where(change == 1), close.where(change == -1)
    ax.set_xlim(close.index[0], close.index[-1])
    ax.set_ylim(close.min() - 5, close.max() + 5)
    ax.axis("off")
    line, = ax.plot([], [], color="#58a6ff", lw=2)
    buy_dots, = ax.plot([], [], "^", color="#3fb950", ms=13)
    sell_dots, = ax.plot([], [], "v", color="#f85149", ms=13)

    total, done = sum(frames), 0
    writer = FFMpegWriter(fps=FPS, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
    with writer.saving(fig, "silent.mp4", dpi=150):
        for i, scene in enumerate(scenes):
            caption.set_text(textwrap.fill(scene["screen"], 20))
            for _ in range(frames[i]):
                done += 1
                k = max(2, int(len(close) * min(1, done / (total * 0.85))))
                line.set_data(close.index[:k], close.iloc[:k])
                buy_dots.set_data(close.index[:k], buys.iloc[:k])
                sell_dots.set_data(close.index[:k], sells.iloc[:k])
                writer.grab_frame()
    plt.close(fig)
    run(["ffmpeg", "-y", "-i", "silent.mp4", "-i", "voice.wav", "-c:v", "copy",
         "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart", str(output)])


def publish_file(path):
    run(["git", "config", "user.name", "reel-bot"])
    run(["git", "config", "user.email", "reel-bot@users.noreply.github.com"])
    run(["git", "add", "-A", "docs"])
    run(["git", "commit", "-m", "New reel"])
    run(["git", "push"])
    owner, repo = os.environ["GITHUB_REPOSITORY"].split("/")
    url = f"https://{owner.lower()}.github.io/{repo}/{path.name}"
    for _ in range(40):
        if requests.head(url, timeout=30).status_code == 200:
            return url
        time.sleep(15)
    raise SystemExit("Video link not live. Check the GitHub Pages setting.")


def ig(method, path, **params):
    params["access_token"] = os.environ["IG_TOKEN"]
    r = requests.request(method, f"{IG}/{path}", params=params, timeout=90)
    if not r.ok:
        raise SystemExit(f"Instagram error: {r.text}")
    return r.json()


def post_reel(url, caption):
    user = ig("GET", "me", fields="user_id")["user_id"]
    box = ig("POST", f"{user}/media", media_type="REELS", video_url=url,
             caption=caption, is_ai_generated="true")["id"]
    for _ in range(30):
        status = ig("GET", box, fields="status_code")["status_code"]
        if status == "FINISHED":
            ig("POST", f"{user}/media_publish", creation_id=box)
            print("Posted!")
            return
        if status in ("ERROR", "EXPIRED"):
            raise SystemExit("Instagram could not process the video")
        time.sleep(20)
    raise SystemExit("Instagram took too long")


def refresh_token():
    r = requests.get("https://graph.instagram.com/refresh_access_token",
                     params={"grant_type": "ig_refresh_token",
                             "access_token": os.environ["IG_TOKEN"]}, timeout=60)
    if not r.ok:
        print("Token not refreshed this time")
        return
    subprocess.run(["gh", "secret", "set", "IG_TOKEN"],
                   input=r.json()["access_token"], text=True, check=True)
    print("Token refreshed")


def main():
    docs = Path("docs")
    docs.mkdir(exist_ok=True)
    (docs / ".nojekyll").touch()

    name, rule, close, pos = pick_strategy()
    data = write_script(name, rule)
    frames = make_voice(data["scenes"])

    for old in docs.glob("*.mp4"):
        old.unlink()
    output = docs / f"reel-{int(time.time())}.mp4"
    make_video(name, close, pos, data["scenes"], frames, output)

    if not POST:
        print("Test run: video made, not posted")
        return

    caption = (f'{data["caption"]}\n\nEducation only, not investment advice.\n'
               "#trading #tradingstrategy #quant #finance")
    post_reel(publish_file(output), caption)
    if dt.date.today().weekday() == 0:
        refresh_token()


if __name__ == "__main__":
    main()
