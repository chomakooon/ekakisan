"""漫画生成エンジン - えかきさん

ストーリーテキストからプロンプトを生成し、SD WebUI の Gradio API で順次画像を生成する。
"""

import random

import requests
from PIL import Image

from image_utils import add_page_numbers, combine_manga_pages
from presets import MANGA_STYLES

SD_API_BASE = "http://127.0.0.1:7860"
TXT2IMG_FN_INDEX = 99

# 日本語キーワード → 英語プロンプトの簡易マッピング
JP_TO_EN = {
    "男の子": "boy",
    "女の子": "girl",
    "男": "man",
    "女": "woman",
    "猫": "cat",
    "犬": "dog",
    "空": "sky",
    "海": "sea, ocean",
    "山": "mountain",
    "森": "forest",
    "街": "city, town",
    "学校": "school",
    "教室": "classroom",
    "家": "house",
    "城": "castle",
    "花": "flower",
    "木": "tree",
    "雨": "rain",
    "雪": "snow",
    "夜": "night",
    "朝": "morning",
    "夕方": "sunset, evening",
    "笑う": "smiling, happy",
    "泣く": "crying, sad",
    "怒る": "angry",
    "走る": "running",
    "戦う": "fighting, battle",
    "飛ぶ": "flying",
    "食べる": "eating",
    "歌う": "singing",
    "踊る": "dancing",
    "座る": "sitting",
    "立つ": "standing",
    "寝る": "sleeping",
    "魔法": "magic, magical",
    "剣": "sword",
    "ドラゴン": "dragon",
    "ロボット": "robot, mecha",
    "宇宙": "space, cosmos",
    "王子": "prince",
    "姫": "princess",
    "勇者": "hero, brave warrior",
    "魔王": "demon lord, dark king",
    "友達": "friends",
    "冒険": "adventure",
    "宝物": "treasure",
    "爆発": "explosion",
    "光": "light, glowing",
    "闇": "darkness, dark",
}


def translate_to_prompt(japanese_text: str) -> str:
    """日本語テキストを英語プロンプトに簡易変換する。

    完全な翻訳ではなく、キーワードマッチングによる簡易変換。
    マッチしないテキストはそのまま残す（SD側で部分的に解釈可能）。
    """
    result_parts = []
    remaining = japanese_text

    for jp, en in sorted(JP_TO_EN.items(), key=lambda x: len(x[0]), reverse=True):
        if jp in remaining:
            result_parts.append(en)
            remaining = remaining.replace(jp, " ")

    # マッチしなかった部分もそのまま追加（英語が混じっている場合など）
    leftover = remaining.strip()
    if leftover and not leftover.isspace():
        cleaned = leftover.replace("、", " ").replace("。", " ").replace("　", " ").strip()
        if cleaned:
            result_parts.append(cleaned)

    return ", ".join(result_parts) if result_parts else japanese_text


def _build_txt2img_data(
    prompt: str,
    negative_prompt: str,
    steps: int,
    cfg_scale: float,
    sampler: str,
    width: int,
    height: int,
    seed: int = -1,
) -> list:
    """txt2img の Gradio API 用データ配列を構築する。"""
    return [
        "",                         # [0]  parameter_47
        prompt,                     # [1]  Prompt
        negative_prompt,            # [2]  Negative prompt
        [],                         # [3]  Styles
        1,                          # [4]  Batch count
        1,                          # [5]  Batch size
        cfg_scale,                  # [6]  CFG Scale
        height,                     # [7]  Height
        width,                      # [8]  Width
        False,                      # [9]  Hires. fix
        0.7,                        # [10] Denoising strength
        2,                          # [11] Upscale by
        "Latent",                   # [12] Upscaler
        0,                          # [13] Hires steps
        0,                          # [14] Resize width to
        0,                          # [15] Resize height to
        "Use same checkpoint",      # [16] Checkpoint (hires)
        "Use same sampler",         # [17] Hires sampling method
        "Use same scheduler",       # [18] Hires schedule type
        "",                         # [19] Hires prompt
        "",                         # [20] Hires negative prompt
        [],                         # [21] Override settings
        "None",                     # [22] Script
        steps,                      # [23] Sampling steps
        sampler,                    # [24] Sampling method
        "Automatic",                # [25] Schedule type
        False,                      # [26] Refiner
        "v1-5-pruned-emaonly.safetensors",  # [27] Checkpoint
        0.8,                        # [28] Switch at
        seed,                       # [29] Seed
        False,                      # [30] Extra
        -1,                         # [31] Variation seed
        0,                          # [32] Variation strength
        0,                          # [33] Resize seed from width
        0,                          # [34] Resize seed from height
        # Script params (X/Y/Z plot defaults)
        False, False, "", "", 0, False, False, "", "",
        "Nothing", "", [], "Nothing", "", [], "Nothing", "", [],
        True, True, False, True, False, False, False, 0, False,
    ]


def _call_txt2img(data: list, session_id: str = "manga") -> Image.Image:
    """Gradio API 経由で txt2img を実行し、生成画像を返す。"""
    payload = {
        "fn_index": TXT2IMG_FN_INDEX,
        "data": data,
        "session_hash": session_id,
    }
    resp = requests.post(
        f"{SD_API_BASE}/api/predict",
        json=payload,
        timeout=120,
    )
    resp.raise_for_status()
    result = resp.json()

    gallery = result["data"][0]
    img_info = gallery[0]

    if img_info.get("is_file"):
        file_path = img_info["name"].split("?")[0]
        return Image.open(file_path)
    else:
        import base64, io
        img_data = base64.b64decode(img_info["data"].split(",")[-1])
        return Image.open(io.BytesIO(img_data))


def generate_manga(
    theme: str,
    pages_text: str,
    style_name: str,
    num_pages: int,
    progress_callback=None,
) -> tuple[list[Image.Image], Image.Image | None, str]:
    """漫画を生成する。

    Args:
        theme: 漫画全体のテーマ・世界観
        pages_text: 各ページの内容（1行1ページ）
        style_name: スタイル名（MANGA_STYLESのキー）
        num_pages: 最大ページ数
        progress_callback: 進捗コールバック (current, total, message) -> None

    Returns:
        (個別ページ画像リスト, 合成画像, ステータスメッセージ)
    """
    lines = [line.strip() for line in pages_text.strip().split("\n") if line.strip()]
    if not lines:
        return [], None, "おはなしが入力されていません。"

    lines = lines[:num_pages]
    total = len(lines)

    style_prefix = MANGA_STYLES.get(style_name, MANGA_STYLES["少年マンガ風"])
    theme_prompt = translate_to_prompt(theme) if theme.strip() else ""

    seed_base = random.randint(1, 999999999)
    negative_prompt = "low quality, worst quality, blurry, deformed, bad anatomy, text, watermark"

    generated_images = []
    for i, line in enumerate(lines):
        page_num = i + 1
        if progress_callback:
            progress_callback(i, total, f"ページ {page_num}/{total} をえかき中...")

        page_prompt = translate_to_prompt(line)
        parts = [style_prefix]
        if theme_prompt:
            parts.append(theme_prompt)
        parts.append(page_prompt)
        parts.append("masterpiece, best quality")
        full_prompt = ", ".join(parts)

        data = _build_txt2img_data(
            prompt=full_prompt,
            negative_prompt=negative_prompt,
            steps=25,
            cfg_scale=7,
            sampler="Euler a",
            width=512,
            height=512,
            seed=seed_base + i,
        )

        try:
            session_id = f"manga_p{page_num}"
            img = _call_txt2img(data, session_id)
            img = add_page_numbers(img, page_num)
            generated_images.append(img)

        except requests.exceptions.ConnectionError:
            return generated_images, None, (
                f"えかきエンジンに接続できません。\n"
                f"Stable Diffusion WebUI が起動しているか確認してください。\n"
                f"（{page_num}ページ目で中断）"
            )
        except requests.exceptions.Timeout:
            return generated_images, None, (
                f"えかきエンジンからの応答がタイムアウトしました。\n"
                f"（{page_num}ページ目で中断）"
            )
        except Exception as e:
            return generated_images, None, (
                f"エラーが発生しました: {e}\n（{page_num}ページ目で中断）"
            )

    if progress_callback:
        progress_callback(total, total, "漫画を合成中...")

    combined = None
    if len(generated_images) >= 2:
        cols = 2 if len(generated_images) <= 4 else 3
        combined = combine_manga_pages(generated_images, cols=cols)

    status = f"全{len(generated_images)}ページの漫画ができました！"
    return generated_images, combined, status
