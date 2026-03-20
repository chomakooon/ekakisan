#!/bin/bash
echo "🎨 えかきさん を起動しています..."
echo "※ Stable Diffusion WebUI が起動している必要があります"
echo "  （別ターミナルで cd ~/stable-diffusion-webui && bash webui.sh）"
echo ""

# SD WebUI の venv があれば使う、なければシステムPython
if [ -d "$HOME/stable-diffusion-webui/venv" ]; then
    source "$HOME/stable-diffusion-webui/venv/bin/activate"
    echo "SD WebUI の Python 環境を使用します"
else
    echo "システムの Python を使用します"
    echo "必要なパッケージ: gradio, Pillow, requests"
fi

cd "$(dirname "$0")"
python app.py
