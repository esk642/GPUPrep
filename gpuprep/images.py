"""그림 파일의 바이트를 풀어 크기를 맞춘다. 그림을 푸는 일은 Pillow가 한다.

GPU용은 gpu/images.py에 있다. 흔한 JPEG만 GPU가 직접 풀고 나머지는 여기에 맡긴다. 그래서 여기의 규칙
(무엇을 받는지, 어디를 자르는지, 언제 작게 푸는지)을 바꿀 때는 함께 고친다.
"""

import io
from dataclasses import dataclass
from functools import cache

import numpy as np

from gpuprep import arrays, jpeg
from gpuprep.file_bytes import Broken, check, each

FORMATS = ("JPEG", "PNG", "WEBP", "BMP", "GIF")

# EXIF에 적힌 방향마다 Pillow의 어떤 transpose()로 바로 세우는지. 5부터는 가로와 세로가 바뀐다.
TURNS = (None, None, 0, 3, 1, 5, 4, 6, 2)
FIRST_SIDEWAYS = 5

# 풀어 놓은 그림이 이보다 크면 받지 않는다. 한 점에 4바이트씩 1GB다. JPEG은 작게 풀 수 있어서 그
# 크기로 본다. Pillow에도 상한이 있지만, 작게 풀기 전의 크기로 정하고 화면에 경고를 찍는다.
MOST_PIXELS = 2**28
# 이보다 큰 그림은 Pillow의 crop()이 위험하다며 경고하거나 거절한다.
MOST_CROPPED = 2**26

# JPEG은 가로세로 1/2, 1/4, 1/8로 작게 풀 수 있고 그만큼 빠르다. 목표의 이 배보다 작아지지 않는
# 만큼만 쓴다. Pillow의 thumbnail()도 이렇게 한다.
SPARE = 2


@dataclass(frozen=True)
class Target:
    WHAT = "그림"
    METHOD = "resize"

    width: int
    height: int
    crop: bool = False
    skip_broken: bool = False

    @property
    def shape(self):
        return self.height, self.width, 3

    @property
    def nbytes(self):
        return self.height * self.width * 3

    def box(self, width, height):
        """원본에서 쓸 부분 (왼쪽, 위, 오른쪽, 아래). Pillow의 ImageOps.fit과 같은 자리다."""
        if not self.crop or width * self.height == height * self.width:
            return 0, 0, width, height
        ratio = self.width / self.height
        wide, high = width, height
        if width / height >= ratio:
            wide = ratio * height
        else:
            high = width / ratio
        left, top = (width - wide) * 0.5, (height - high) * 0.5
        return left, top, left + wide, top + high

    def lines(self, width, height):
        """세로를 줄일 때 필요한 줄 (처음, 끝). 나머지 줄은 가로를 줄일 필요도 없다."""
        _, top, _, bottom = self.box(width, height)
        reach = int(max((bottom - top) / self.height, 1)) + 2
        return max(int(top) - reach, 0), min(int(bottom) + reach, height)

    def smallest(self, width, height):
        """작게 풀어도 되는 가장 작은 크기."""
        left, top, right, bottom = self.box(width, height)
        return (
            max(int(SPARE * self.width * width / (right - left)), 1),
            max(int(SPARE * self.height * height / (bottom - top)), 1),
        )


def resized(values, target):
    """그림마다 (세로, 가로, 3) 크기의 RGB 배열로."""
    valid = values.is_valid().to_numpy(zero_copy_only=False)
    rows = np.zeros((len(values), target.nbytes), np.uint8)
    valid[list(draw(values, target, rows))] = False
    return arrays.from_rows(rows, target.shape, valid)


def draw(values, target, rows):
    """그림을 rows의 같은 행에 그린다. 풀지 못한 행의 {번호: 이유}."""

    def work(row):
        rows[row] = np.frombuffer(_drawn(values[row].as_py(), target), np.uint8)

    problems = each(np.flatnonzero(values.is_valid()), work)
    check(problems, target)
    return problems


def _drawn(content, target):
    try:
        image = _opened(io.BytesIO(content))
        if image.format not in ("JPEG", "MPO"):
            # 작게 풀 수 없는 형식이다. PNG는 방향이 그림 뒤에 적혀 있기도 해서 먼저 푼다.
            _check_size(image)
            image.load()
        turn = _turn(image)
        size = upright(image.size, turn)
        image.draft(None, upright(target.smallest(*size), turn))
        _check_size(image)
        image.load()
        if image.mode.startswith("I"):
            image = _upper_bits(image)
        if image.mode != "RGB":
            image = image.convert("RGB")
        if turn != 1:
            image = image.transpose(TURNS[turn])
    except (MemoryError, Broken):
        raise
    except Exception as error:
        # 손상된 파일에서 Pillow가 내는 오류는 종류가 정해져 있지 않다.
        raise Broken(_reason(error)) from error
    return _fitted(image, target).tobytes()


@cache
def _openers():
    """형식마다 (앞부분을 보고 그 형식인지 답하는 함수, 여는 함수)."""
    from PIL import (  # noqa: F401  불러오면 스스로 Image.OPEN에 등록한다.
        BmpImagePlugin,
        GifImagePlugin,
        Image,
        JpegImagePlugin,
        PngImagePlugin,
        WebPImagePlugin,
    )

    return [Image.OPEN[name][::-1] for name in FORMATS]


def _opened(file):
    """Image.open()과 같다. 다만 큰 그림이라고 거절하거나 경고하지 않는다."""
    head = file.read(16)
    for accepts, start in _openers():
        answer = accepts(head)
        if isinstance(answer, str):
            raise Broken(answer)  # Pillow가 이 형식 없이 설치됐다.
        if answer:
            file.seek(0)
            return start(file, "")
    raise Broken(f"{', '.join(FORMATS)} 그림이 아닙니다")


def _check_size(image):
    width, height = image.size
    if width * height > MOST_PIXELS:
        raise Broken(
            f"그림이 {width:,}x{height:,}이라 너무 큽니다. 작게 줄여서 저장해 두어야 합니다"
        )


def _turn(image):
    """사진을 어느 쪽으로 돌려 봐야 하는지 (1~8). 적혀 있지 않으면 1."""
    exif = image.info.get("exif") or b""
    # GPU와 같은 코드로 읽는다. 앞에 있는 다른 태그가 망가졌어도 방향은 알 수 있다.
    turn = jpeg.find_turn(np.frombuffer(exif.removeprefix(b"Exif\0\0"), np.uint8))
    if turn < 1:
        try:
            # EXIF에 없으면 XMP에 있을 수 있다. GPU는 이런 사진을 여기에 맡긴다.
            turn = image.getexif().get(jpeg.ORIENTATION, 1)
        except MemoryError:
            raise
        except Exception:
            turn = 1  # 방향을 적은 곳이 망가졌을 뿐이고 그림은 멀쩡할 수 있다.
    return turn if turn in range(1, 9) else 1


def _upper_bits(image):
    """한 점이 16비트인 흑백. 컬러는 Pillow가 풀면서 위쪽 8비트만 남기므로 똑같이 한다."""
    from PIL import Image

    return Image.fromarray((np.asarray(image) >> 8).astype(np.uint8))


def _fitted(image, target):
    """가로를 먼저 줄이고 세로를 줄인다.

    Pillow에 한 번에 맡기면 순서에 따라 값이 1씩 달라지는데, 어느 쪽을 먼저 할지는 Pillow의 버전과
    그림의 모양에 따라 다르다.
    """
    from PIL.Image import Resampling

    width, height = image.size
    left, top, right, bottom = target.box(width, height)
    first, last = target.lines(width, height)
    top, bottom, lines = top - first, bottom - first, last - first
    if lines < height and width * lines <= MOST_CROPPED:
        # 쓰지 않을 줄을 먼저 잘라 내면 조금 빠르다.
        image, first = image.crop((0, first, width, last)), 0
    box = left, first, right, first + lines
    image = image.resize((target.width, lines), Resampling.BILINEAR, box)
    box = 0, top, target.width, bottom
    return image.resize((target.width, target.height), Resampling.BILINEAR, box)


def _reason(error):
    if type(error).__name__ == "DecompressionBombError":
        return "그림이 너무 큽니다. 작게 줄여서 저장해 두어야 합니다"
    return f"파일이 손상됐습니다 ({error})"


def upright(size, turn):
    """바로 세웠을 때의 (가로, 세로). 거꾸로 부르면 원래 크기가 된다."""
    return size[::-1] if turn >= FIRST_SIDEWAYS else size


def measured(file):
    """그림의 앞부분만 읽어 아는 것. 알 수 없으면 비어 있다. file은 파일의 처음에 있어야 한다."""
    try:
        image = _opened(file)
        is_told = image.format != "PNG" or "exif" in image.info or _has_late_turn(file)
        width, height = upright(image.size, _turn(image) if is_told else 1)
    except MemoryError:
        raise
    except Exception as error:
        if getattr(error, "errno", None):
            raise  # 그림이 아닌 것이 아니라 디스크에서 읽지 못한 것이다.
        return {}
    return {"width": width, "height": height}


def _has_late_turn(file):
    """PNG에서 그림보다 뒤에 방향이 적혀 있을 수 있는지.

    Pillow는 뒤를 보려고 그림을 다 풀어서 천 배쯤 느리다. 여기서는 조각의 이름만 따라간다.
    """
    at, names = 8, (b"Raw profile type exif", b"XML:com.adobe.xmp")
    while True:
        file.seek(at)
        head = file.read(8 + len(names[0]))
        if len(head) < 8:
            return False
        if head[4:8] == b"eXIf" or head[8:].startswith(names):
            return True
        at += 12 + int.from_bytes(head[:4], "big")
