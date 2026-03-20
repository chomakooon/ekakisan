"""画像合成・レイアウトユーティリティ - えかきさん"""

import io
import math
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def combine_manga_pages(images: list[Image.Image], cols: int = 2) -> Image.Image:
    """画像リストをグリッドレイアウトに合成する。

    Args:
        images: PIL Imageのリスト
        cols: 列数（デフォルト2）

    Returns:
        合成されたPIL Image
    """
    if not images:
        raise ValueError("画像リストが空です")

    rows = math.ceil(len(images) / cols)

    # 全画像を同一サイズにリサイズ（最初の画像のサイズに合わせる）
    base_w, base_h = images[0].size
    padding = 10
    border = 3

    canvas_w = cols * base_w + (cols + 1) * padding
    canvas_h = rows * base_h + (rows + 1) * padding

    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    for i, img in enumerate(images):
        row = i // cols
        col = i % cols
        resized = img.resize((base_w, base_h), Image.LANCZOS)

        x = padding + col * (base_w + padding)
        y = padding + row * (base_h + padding)

        # 枠線を描画
        draw.rectangle(
            [x - border, y - border, x + base_w + border - 1, y + base_h + border - 1],
            outline=(0, 0, 0),
            width=border,
        )
        canvas.paste(resized, (x, y))

    return canvas


def add_page_numbers(image: Image.Image, number: int) -> Image.Image:
    """画像の右下にページ番号を追加する。

    Args:
        image: 元のPIL Image
        number: ページ番号

    Returns:
        ページ番号が追加されたPIL Image
    """
    img = image.copy()
    draw = ImageDraw.Draw(img)

    text = str(number)
    font_size = max(20, img.width // 20)

    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", font_size)
    except (OSError, IOError):
        font = ImageFont.load_default()

    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    margin = 10
    x = img.width - text_w - margin
    y = img.height - text_h - margin

    # 背景を描画して読みやすくする
    bg_padding = 5
    draw.rectangle(
        [x - bg_padding, y - bg_padding, x + text_w + bg_padding, y + text_h + bg_padding],
        fill=(255, 255, 255, 200),
    )
    draw.text((x, y), text, fill=(0, 0, 0), font=font)

    return img


def save_as_pdf(images: list[Image.Image], path: str) -> str:
    """画像リストをPDFに変換して保存する。

    Args:
        images: PIL Imageのリスト
        path: 保存先パス

    Returns:
        保存したファイルのパス
    """
    if not images:
        raise ValueError("画像リストが空です")

    rgb_images = [img.convert("RGB") for img in images]
    rgb_images[0].save(
        path,
        save_all=True,
        append_images=rgb_images[1:],
        resolution=150,
    )
    return path


def save_as_zip(images: list[Image.Image], path: str) -> str:
    """画像リストをZIP圧縮して保存する。

    Args:
        images: PIL Imageのリスト
        path: 保存先パス

    Returns:
        保存したファイルのパス
    """
    if not images:
        raise ValueError("画像リストが空です")

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for i, img in enumerate(images):
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            zf.writestr(f"page_{i + 1:02d}.png", buf.getvalue())

    return path
