import os
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "habitat-lab", ".env"))
client = OpenAI(
    api_key=os.environ["GATEWAY_KEYS"].split(",")[0].strip(),
    base_url="https://qwen.wenxiao.link/v1",
    max_retries=0,
    default_headers={"User-Agent": "curl/8.4.0"},
)
r = client.chat.completions.create(
    model="qwen3-vl-plus", temperature=0,
    messages=[{"role": "user", "content": "Say hello in one word."}],
)
print(r.choices[0].message.content)