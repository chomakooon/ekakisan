"""用途別プリセット定義 - えかきさん"""

PRESETS = {
    "おまかせ": {
        "prompt_prefix": "masterpiece, best quality, highly detailed",
        "negative": "low quality, worst quality, blurry, deformed",
        "steps": 20,
        "cfg": 7,
        "sampler": "DPM++ 2M",
        "w": 512,
        "h": 512,
    },
    "ロゴ・アイコン": {
        "prompt_prefix": "logo design, simple, clean, vector style, white background",
        "negative": "photo, realistic, complex background, text",
        "steps": 30,
        "cfg": 9,
        "sampler": "DPM++ 2M",
        "w": 512,
        "h": 512,
    },
    "漫画・イラスト": {
        "prompt_prefix": "anime style, manga, illustration, detailed",
        "negative": "photo, realistic, 3d render, low quality",
        "steps": 25,
        "cfg": 7,
        "sampler": "Euler a",
        "w": 512,
        "h": 768,
    },
    "風景・背景": {
        "prompt_prefix": "landscape, scenery, beautiful, detailed background",
        "negative": "person, human, character, low quality",
        "steps": 30,
        "cfg": 7,
        "sampler": "DPM++ 2M",
        "w": 768,
        "h": 512,
    },
    "キャラクター": {
        "prompt_prefix": "character design, full body, detailed, anime",
        "negative": "multiple characters, bad anatomy, low quality",
        "steps": 25,
        "cfg": 7,
        "sampler": "Euler a",
        "w": 512,
        "h": 768,
    },
    "リアル写真風": {
        "prompt_prefix": "photorealistic, ultra detailed, 8k, professional photo",
        "negative": "anime, cartoon, drawing, painting, low quality",
        "steps": 30,
        "cfg": 7,
        "sampler": "DPM++ 2M SDE",
        "w": 512,
        "h": 512,
    },
    "ドット絵": {
        "prompt_prefix": "pixel art, 16bit, retro game style, clean pixels",
        "negative": "realistic, photo, blurry, smooth",
        "steps": 20,
        "cfg": 9,
        "sampler": "Euler",
        "w": 512,
        "h": 512,
    },
    "水彩画風": {
        "prompt_prefix": "watercolor painting, artistic, soft colors, traditional media",
        "negative": "digital, 3d, photo, sharp lines",
        "steps": 25,
        "cfg": 7,
        "sampler": "Euler a",
        "w": 512,
        "h": 512,
    },
}

MANGA_STYLES = {
    "少年マンガ風": "shonen manga style, bold lines, dynamic, action",
    "少女マンガ風": "shoujo manga style, sparkles, soft, romantic, flower background",
    "アメコミ風": "american comic style, bold colors, superhero, dynamic",
    "絵本風": "children book illustration, gentle, colorful, simple, warm",
    "4コマ漫画風": "4koma manga, simple, cute, chibi style",
}

# 絵のこまかさ (1-5) → steps マッピング
DETAIL_STEPS = {1: 10, 2: 20, 3: 30, 4: 40, 5: 50}

# 言葉への忠実度 (1-5) → cfg_scale マッピング
CFG_SCALE_MAP = {1: 3, 2: 5, 3: 7, 4: 9, 5: 12}

# 絵の大きさ
SIZE_MAP = {
    "正方形": (512, 512),
    "横長": (768, 512),
    "たて長": (512, 768),
}
