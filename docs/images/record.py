"""예제를 터미널에서 실행하며 기록하고, 그것을 GIF로 그린다.

    uv run --extra gpu --group docs python docs/images/record.py docs/images/run.py \\
        --folder captures가/있는/폴더 --code

지금 폴더의 gpuprep으로 실행하므로, 코드를 고쳤으면 고친 화면이 나온다. 화면이 아니라 글자를
기록해서 다른 창이나 폴더 경로는 들어가지 않는다. 가상 터미널이 있는 Linux, macOS, WSL에서 된다.
"""

import argparse
import fcntl
import os
import pty
import struct
import subprocess
import sys
import termios
import time
from operator import sub
from pathlib import Path

import pyte
from PIL import Image, ImageDraw, ImageFont

COLUMNS, LINES = 100, 24
FRAME_SECONDS = 0.1
FIRST_SECONDS, LAST_SECONDS = 1, 4  # 명령과 결과를 읽을 시간

FONTS = "DejaVuSansMono.ttf", "Menlo.ttc", "LiberationMono-Regular.ttf"
FONT_SIZE, LINE_HEIGHT, MARGIN = 15, 20, 14
BACKGROUND, TEXT, CODE, PROMPT = "#14161a", "#e6edf3", "#8b949e", "#7ee787"
# pyte가 쓰는 이름이다. 어두운 노랑을 brown이라고 부른다.
COLORS = {
    "black": "#484f58",
    "red": "#ff7b72",
    "green": "#7ee787",
    "brown": "#ffd866",
    "blue": "#79c0ff",
    "magenta": "#d2a8ff",
    "cyan": "#76e3ea",
    "white": TEXT,
}


def record(demo, folder):
    """예제를 실행하고 [(시작한 뒤의 초, 나온 것), ...]을 준다."""
    ours, theirs = pty.openpty()
    fcntl.ioctl(theirs, termios.TIOCSWINSZ, struct.pack("HHHH", LINES, COLUMNS, 0, 0))
    began = time.monotonic()
    process = subprocess.Popen(
        [sys.executable, demo],
        cwd=folder,
        stdin=theirs,
        stdout=theirs,
        stderr=theirs,
        env=os.environ | {"TERM": "xterm-256color"},
    )
    os.close(theirs)
    output = []
    while True:
        try:
            data = os.read(ours, 65536)
        except OSError:  # Linux는 프로그램이 터미널을 닫으면 오류를 낸다.
            break
        if not data:
            break
        output.append((time.monotonic() - began, data))
    os.close(ours)
    if process.wait():
        text = b"".join(data for _, data in output).decode("utf-8", "replace")
        sys.exit(
            f"{text}\n{demo.name}이 실패해서 GIF를 만들지 않았습니다. "
            "위의 오류를 고치고 다시 실행하세요."
        )
    return output


def replay(output):
    """화면이 바뀔 때마다의 [(초, 줄들), ...]로 바꾼다. 줄은 (칸, 글자, 색)의 목록이다."""
    screen = pyte.Screen(COLUMNS, LINES)
    stream = pyte.ByteStream(screen)
    shots = [(0, [])]
    for number, (seconds, data) in enumerate(output):
        stream.feed(data)
        frame = int(seconds / FRAME_SECONDS)
        if number + 1 < len(output) and int(output[number + 1][0] / FRAME_SECONDS) == frame:
            continue
        rows = [
            [
                (column, cell.data, COLORS.get(cell.fg.removeprefix("bright"), TEXT))
                for column, cell in sorted(screen.buffer[line].items())
                if cell.data.strip()
            ]
            for line in range(LINES)
        ]
        while rows and not rows[-1]:
            rows.pop()
        if rows != shots[-1][1]:
            shots.append((seconds, rows))
    return shots


def draw(shots, above, font, target):
    """above의 줄들을 위에 두고, 그 아래에 화면을 한 장씩 그린다."""
    width = font.getlength("M")
    above = [
        [(column, character, color) for column, character in enumerate(line)]
        for line, color in above
    ]
    longest = max(
        row[-1][0] + 1 for row in above + [row for _, rows in shots for row in rows] if row
    )
    size = (
        int(longest * width) + 2 * MARGIN,
        (len(above) + max(len(rows) for _, rows in shots)) * LINE_HEIGHT + 2 * MARGIN,
    )
    images = []
    for _, rows in shots:
        image = Image.new("RGB", size, BACKGROUND)
        pen = ImageDraw.Draw(image)
        for line, row in enumerate(above + rows):
            for column, character, color in row:
                pen.text(
                    (MARGIN + column * width, MARGIN + line * LINE_HEIGHT),
                    character,
                    font=font,
                    fill=color,
                )
        images.append(image)
    changed = [seconds for seconds, _ in shots]
    times = [*map(sub, changed[1:], changed), LAST_SECONDS]
    times[0] += FIRST_SECONDS
    # 모든 장이 같은 색표를 써야 파일이 작다.
    palette = images[-1].quantize(32)
    frames = [image.quantize(palette=palette, dither=Image.Dither.NONE) for image in images]
    frames[0].save(
        target,
        save_all=True,
        append_images=frames[1:],
        loop=0,
        optimize=True,
        duration=[round(seconds * 1000) for seconds in times],
    )


def find_font(chosen):
    for name in [chosen] if chosen else FONTS:
        try:
            return ImageFont.truetype(name, FONT_SIZE)
        except OSError:
            pass
    sys.exit("글꼴을 찾지 못했습니다. --font로 폭이 일정한 글꼴 파일을 알려주세요.")


def main():
    parser = argparse.ArgumentParser(description="예제를 실행한 화면을 GIF로 만든다.")
    parser.add_argument("demo", type=Path)
    parser.add_argument("gif", type=Path, nargs="?", help="적지 않으면 예제 옆")
    parser.add_argument("--folder", type=Path, help="예제를 실행할 폴더")
    parser.add_argument("--code", action="store_true", help="예제의 코드도 보여준다")
    parser.add_argument("--font", help="폭이 일정한 글꼴 파일")
    args = parser.parse_args()
    font = find_font(args.font)
    above = [(f"$ python {args.demo.name}", PROMPT)]
    if args.code:
        code = args.demo.read_text(encoding="utf-8").rstrip().split("\n")
        above = [
            (f"$ cat {args.demo.name}", PROMPT),
            *((line, CODE) for line in code),
            ("", CODE),
            *above,
        ]
    target = args.gif or args.demo.with_suffix(".gif")
    draw(replay(record(args.demo.resolve(), args.folder)), above, font, target)
    print(f"{target}: {target.stat().st_size / 1000:.0f}KB")


if __name__ == "__main__":
    main()
