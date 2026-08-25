import os, base64, io
from openai import OpenAI
from dotenv import load_dotenv
from PIL import Image

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "habitat-lab", ".env"))
client = OpenAI(
    api_key=os.environ["GATEWAY_KEYS"].split(",")[0].strip(),
    base_url="https://qwen.wenxiao.link/v1",
    max_retries=0,
    default_headers={"User-Agent": "curl/8.4.0"},
)

def probe(color):
    img = Image.new("RGB", (200, 200), color)
    buf = io.BytesIO(); img.save(buf, format="JPEG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    r = client.chat.completions.create(
        model="qwen3-vl-plus", temperature=0,
        messages=[{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}},
            {"type": "text", "text": "What color is this image? One word."},
        ]}],
    )
    return r.choices[0].message.content.strip()

print("red image  ->", probe((220, 20, 20)))
print("green image ->", probe((20, 200, 20)))