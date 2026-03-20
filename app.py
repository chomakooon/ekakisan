"""えかきさん - かんたんお絵かきアプリ

Stable Diffusion WebUI の日本語UIラッパー。
中学生でも直感的に使えるシンプルなインターフェース。

SD WebUI の Gradio 内部 API (/api/predict) を使用して通信する。
"""

import os
import threading
import time
from datetime import datetime
from pathlib import Path

import gradio as gr
import requests
from PIL import Image

from manga_engine import generate_manga
from presets import CFG_SCALE_MAP, DETAIL_STEPS, MANGA_STYLES, PRESETS, SIZE_MAP

SD_API_BASE = "http://127.0.0.1:7860"
OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# SD WebUI の txt2img 生成に使う Gradio fn_index
# Endpoint 99: txt2img generate (submit trigger)
TXT2IMG_FN_INDEX = 99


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
    """txt2img の Gradio API 用データ配列を構築する。

    Endpoint 99 のパラメータ順序:
      [0]  parameter_47 (Label/JSON)
      [1]  Prompt
      [2]  Negative prompt
      [3]  Styles
      [4]  Batch count
      [5]  Batch size
      [6]  CFG Scale
      [7]  Height
      [8]  Width
      [9]  Hires. fix
      [10] Denoising strength
      [11] Upscale by
      [12] Upscaler
      [13] Hires steps
      [14] Resize width to
      [15] Resize height to
      [16] Checkpoint (hires)
      [17] Hires sampling method
      [18] Hires schedule type
      [19] Hires prompt
      [20] Hires negative prompt
      [21] Override settings
      [22] Script
      [23] Sampling steps
      [24] Sampling method
      [25] Schedule type
      [26] Refiner
      [27] Checkpoint (refiner)
      [28] Switch at
      [29] Seed
      [30] Extra
      [31-34] Variation seed settings
      [35-61] Script-specific params (X/Y/Z plot etc.)
    """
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


def _call_txt2img(data: list, session_id: str = "ekakisan") -> Image.Image:
    """Gradio API 経由で txt2img を実行し、生成画像を返す。"""
    payload = {
        "fn_index": TXT2IMG_FN_INDEX,
        "data": data,
        "session_hash": session_id,
    }
    resp = requests.post(
        f"{SD_API_BASE}/api/predict",
        json=payload,
        timeout=300,
    )
    resp.raise_for_status()
    result = resp.json()

    # Gallery の最初の画像を取得
    gallery = result["data"][0]
    img_info = gallery[0]

    if img_info.get("is_file"):
        # ファイルパスから読み込み（クエリストリング除去）
        file_path = img_info["name"].split("?")[0]
        return Image.open(file_path)
    else:
        # base64 データの場合
        import base64, io
        img_data = base64.b64decode(img_info["data"].split(",")[-1])
        return Image.open(io.BytesIO(img_data))


# ─── SD WebUI API ヘルパー ───────────────────────────────────


def check_connection() -> tuple[bool, str]:
    """SD WebUIへの接続テスト。"""
    try:
        resp = requests.get(f"{SD_API_BASE}/internal/ping", timeout=5)
        resp.raise_for_status()

        # モデル情報を config から取得
        cfg_resp = requests.get(f"{SD_API_BASE}/config", timeout=5)
        cfg_resp.raise_for_status()
        return True, "接続OK - えかきエンジンが動いています"
    except Exception:
        return False, "接続NG - Stable Diffusion WebUI が起動していません"


def get_model_list() -> list[str]:
    """利用可能なモデル一覧を取得（config から抽出）。"""
    try:
        resp = requests.get(f"{SD_API_BASE}/info", timeout=5)
        resp.raise_for_status()
        info = resp.json()
        # Endpoint 0 の returns からモデルリストを取得
        ep0 = info.get("unnamed_endpoints", {}).get("0", {})
        returns = ep0.get("returns", [])
        for r in returns:
            desc = r.get("python_type", {}).get("description", "")
            if "Option from:" in desc:
                # "Option from: ['model1', 'model2']" をパース
                import ast
                list_str = desc.split("Option from:")[1].strip()
                return ast.literal_eval(list_str)
        return ["(モデル情報を取得できません)"]
    except Exception:
        return ["(接続できません)"]


def get_current_model() -> str:
    """現在のモデルを取得。"""
    models = get_model_list()
    if models and not models[0].startswith("("):
        return models[0]
    return "(不明)"


def set_model(model_title: str) -> str:
    """モデルを変更する（Endpoint 0 を呼び出し）。"""
    # 注意: --api なしではモデル変更APIが限定的。
    # config endpoint経由では変更できないため、ここでは情報表示のみ。
    return (
        f"モデル「{model_title}」が選択されています。\n"
        f"モデルの切り替えは SD WebUI 本体の画面で行ってください。"
    )


def get_progress() -> float:
    """生成進捗を取得（0.0〜1.0）。"""
    try:
        resp = requests.post(
            f"{SD_API_BASE}/internal/progress",
            json={},
            timeout=3,
        )
        resp.raise_for_status()
        return resp.json().get("progress", 0.0)
    except Exception:
        return 0.0


# ─── イラスト生成 ────────────────────────────────────────


def generate_image(
    prompt_text: str,
    preset_name: str,
    detail_level: int,
    cfg_level: int,
    size_name: str,
    progress=gr.Progress(track_tqdm=False),
):
    """イラストを生成する。"""
    if not prompt_text.strip():
        raise gr.Error("どんな絵をかきたいか入力してね！")

    preset = PRESETS.get(preset_name, PRESETS["おまかせ"])

    # プロンプト構築
    full_prompt = f"{preset['prompt_prefix']}, {prompt_text.strip()}"
    negative = preset["negative"]

    # パラメータ上書き
    steps = DETAIL_STEPS.get(detail_level, preset["steps"])
    cfg_scale = CFG_SCALE_MAP.get(cfg_level, preset["cfg"])

    # サイズ決定（プリセットのデフォルト or ユーザー選択）
    w, h = SIZE_MAP.get(size_name, (preset["w"], preset["h"]))

    # Gradio API データ構築
    data = _build_txt2img_data(
        prompt=full_prompt,
        negative_prompt=negative,
        steps=steps,
        cfg_scale=cfg_scale,
        sampler=preset["sampler"],
        width=w,
        height=h,
    )

    # 進捗ポーリング用のスレッド
    generating = threading.Event()
    generating.set()

    def poll_progress():
        while generating.is_set():
            p = get_progress()
            if p > 0:
                progress(p, desc=f"えかき中... {int(p * 100)}%")
            time.sleep(0.5)

    poll_thread = threading.Thread(target=poll_progress, daemon=True)
    poll_thread.start()

    try:
        progress(0, desc="えかきエンジンに送信中...")
        session_id = f"ekaki_{datetime.now().strftime('%H%M%S')}"
        img = _call_txt2img(data, session_id)
    except requests.exceptions.ConnectionError:
        raise gr.Error(
            "えかきエンジンに接続できません。\n"
            "Stable Diffusion WebUI が起動しているか確認してください。"
        )
    except requests.exceptions.Timeout:
        raise gr.Error("タイムアウトしました。もう一度試してください。")
    except Exception as e:
        raise gr.Error(f"エラーが発生しました: {e}")
    finally:
        generating.clear()
        poll_thread.join(timeout=2)

    # 保存
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = OUTPUT_DIR / f"illust_{timestamp}.png"
    img.save(save_path)

    return img


# ─── 漫画生成 ─────────────────────────────────────────


def generate_manga_ui(
    theme: str,
    pages_text: str,
    style_name: str,
    num_pages: int,
    progress=gr.Progress(track_tqdm=False),
):
    """漫画生成UIコールバック。"""
    if not pages_text.strip():
        raise gr.Error("おはなしを入力してね！（1行が1ページになるよ）")

    def progress_callback(current, total, message):
        if total > 0:
            progress(current / total, desc=message)

    pages, combined, status = generate_manga(
        theme=theme,
        pages_text=pages_text,
        style_name=style_name,
        num_pages=int(num_pages),
        progress_callback=progress_callback,
    )

    if not pages:
        raise gr.Error(status)

    # 保存
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for i, img in enumerate(pages):
        save_path = OUTPUT_DIR / f"manga_{timestamp}_p{i + 1:02d}.png"
        img.save(save_path)

    if combined:
        combined_path = OUTPUT_DIR / f"manga_{timestamp}_combined.png"
        combined.save(combined_path)

    return pages, combined, status


def download_manga_zip(pages_text: str):
    """漫画ページをZIPでダウンロード。"""
    from image_utils import save_as_zip

    manga_files = sorted(OUTPUT_DIR.glob("manga_*_p*.png"), reverse=True)
    if not manga_files:
        raise gr.Error("ダウンロードする漫画がありません。先に漫画をつくってね！")

    latest_prefix = "_".join(manga_files[0].stem.split("_")[:2])
    latest_files = sorted(
        [f for f in manga_files if f.stem.startswith(latest_prefix)]
    )

    images = [Image.open(f) for f in latest_files]
    zip_path = str(OUTPUT_DIR / f"{latest_prefix}.zip")
    save_as_zip(images, zip_path)
    return zip_path


def download_manga_pdf():
    """漫画ページをPDFでダウンロード。"""
    from image_utils import save_as_pdf

    manga_files = sorted(OUTPUT_DIR.glob("manga_*_p*.png"), reverse=True)
    if not manga_files:
        raise gr.Error("ダウンロードする漫画がありません。先に漫画をつくってね！")

    latest_prefix = "_".join(manga_files[0].stem.split("_")[:2])
    latest_files = sorted(
        [f for f in manga_files if f.stem.startswith(latest_prefix)]
    )

    images = [Image.open(f) for f in latest_files]
    pdf_path = str(OUTPUT_DIR / f"{latest_prefix}.pdf")
    save_as_pdf(images, pdf_path)
    return pdf_path


# ─── 設定タブ ─────────────────────────────────────────


def test_connection():
    """接続テストを実行。"""
    ok, msg = check_connection()
    indicator = "🟢" if ok else "🔴"
    return f"{indicator} {msg}"


def refresh_models():
    """モデルリストを更新。"""
    return gr.Dropdown(choices=get_model_list(), value=get_current_model())


def change_model(model_name: str):
    """モデルを変更。"""
    if not model_name or model_name.startswith("("):
        return "モデルを選択してください"
    return set_model(model_name)


# ─── UI構築 ──────────────────────────────────────────


def build_ui():
    """Gradio UIを構築する。"""

    with gr.Blocks(
        title="えかきさん - かんたんお絵かきアプリ",
        theme=gr.themes.Soft(),
        css="""
        .main-title { text-align: center; margin-bottom: 5px; }
        .sub-title { text-align: center; color: #666; font-size: 0.9em; margin-bottom: 15px; }
        """,
    ) as app:
        gr.HTML("<h1 class='main-title'>えかきさん</h1>")
        gr.HTML("<p class='sub-title'>かんたんお絵かきアプリ</p>")

        # ── タブ1: イラストをつくる ──
        with gr.Tab("イラストをつくる"):
            with gr.Row():
                with gr.Column(scale=1):
                    prompt_input = gr.Textbox(
                        label="どんな絵をかきたい？",
                        placeholder="例: かわいい猫が花畑で遊んでいる",
                        lines=3,
                    )
                    preset_dropdown = gr.Dropdown(
                        label="つかいみち",
                        choices=list(PRESETS.keys()),
                        value="おまかせ",
                    )
                    detail_slider = gr.Slider(
                        label="絵のこまかさ",
                        minimum=1,
                        maximum=5,
                        step=1,
                        value=2,
                        info="1=はやい / 5=きれい",
                    )
                    cfg_slider = gr.Slider(
                        label="あなたの言葉にどれくらい従う？",
                        minimum=1,
                        maximum=5,
                        step=1,
                        value=3,
                        info="1=自由に / 5=忠実に",
                    )
                    size_radio = gr.Radio(
                        label="絵の大きさ",
                        choices=["正方形", "横長", "たて長"],
                        value="正方形",
                    )
                    generate_btn = gr.Button(
                        "絵をかく！",
                        variant="primary",
                        size="lg",
                    )

                with gr.Column(scale=1):
                    output_image = gr.Image(
                        label="できた絵",
                        type="pil",
                        height=512,
                    )

            generate_btn.click(
                fn=generate_image,
                inputs=[prompt_input, preset_dropdown, detail_slider, cfg_slider, size_radio],
                outputs=[output_image],
            )

        # ── タブ2: 漫画をつくる ──
        with gr.Tab("漫画をつくる"):
            with gr.Row():
                with gr.Column(scale=1):
                    manga_theme = gr.Textbox(
                        label="おはなしのテーマ",
                        placeholder="例: ファンタジーの世界で冒険する少年",
                        lines=2,
                    )
                    manga_pages = gr.Textbox(
                        label="おはなし（1行が1ページになるよ）",
                        placeholder="例:\n男の子が森を歩いている\nドラゴンに出会う\n友達になって空を飛ぶ",
                        lines=8,
                    )
                    manga_style = gr.Dropdown(
                        label="絵のスタイル",
                        choices=list(MANGA_STYLES.keys()),
                        value="少年マンガ風",
                    )
                    manga_num_pages = gr.Slider(
                        label="ページ数",
                        minimum=2,
                        maximum=12,
                        step=1,
                        value=4,
                    )
                    manga_generate_btn = gr.Button(
                        "漫画をつくる！",
                        variant="primary",
                        size="lg",
                    )

                with gr.Column(scale=1):
                    manga_status = gr.Textbox(
                        label="じょうたい",
                        interactive=False,
                    )
                    manga_gallery = gr.Gallery(
                        label="できた漫画",
                        columns=2,
                        height=400,
                    )
                    manga_combined = gr.Image(
                        label="まとめ表示",
                        type="pil",
                    )

            with gr.Row():
                download_zip_btn = gr.Button("ZIPでダウンロード")
                download_pdf_btn = gr.Button("PDFでダウンロード")
                download_file = gr.File(label="ダウンロード")

            manga_generate_btn.click(
                fn=generate_manga_ui,
                inputs=[manga_theme, manga_pages, manga_style, manga_num_pages],
                outputs=[manga_gallery, manga_combined, manga_status],
            )
            download_zip_btn.click(
                fn=download_manga_zip,
                inputs=[manga_pages],
                outputs=[download_file],
            )
            download_pdf_btn.click(
                fn=download_manga_pdf,
                inputs=[],
                outputs=[download_file],
            )

        # ── タブ3: 設定 ──
        with gr.Tab("設定"):
            gr.Markdown("### えかきエンジンの状態")
            with gr.Row():
                connection_status = gr.Textbox(
                    label="接続状態",
                    interactive=False,
                    value="（テストボタンを押してください）",
                )
                test_btn = gr.Button("接続テスト")
            test_btn.click(fn=test_connection, outputs=[connection_status])

            gr.Markdown("### つかう絵のもと（モデル）")
            with gr.Row():
                model_dropdown = gr.Dropdown(
                    label="モデル選択",
                    choices=["（更新ボタンを押してください）"],
                )
                refresh_btn = gr.Button("モデル一覧を更新")
            model_change_status = gr.Textbox(
                label="変更結果",
                interactive=False,
            )
            change_model_btn = gr.Button("モデルを変更")

            refresh_btn.click(fn=refresh_models, outputs=[model_dropdown])
            change_model_btn.click(
                fn=change_model,
                inputs=[model_dropdown],
                outputs=[model_change_status],
            )

            gr.Markdown("### 絵の保存先フォルダ")
            gr.Textbox(
                label="保存先",
                value=str(OUTPUT_DIR.resolve()),
                interactive=False,
            )

    return app


if __name__ == "__main__":
    app = build_ui()
    app.queue()
    app.launch(
        server_name="127.0.0.1",
        server_port=7861,
        inbrowser=True,
        share=False,
    )
