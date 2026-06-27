import os
import re
import base64
from openai import OpenAI


def get_openai_client():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY must be set before querying the VLM.")
    return OpenAI(api_key=api_key)


def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def Qwen(image_path, prompt, model_version="qwen-vl-max-latest"):
    model_version = model_version or "qwen-vl-max-latest"
    base64_image = encode_image(image_path)
    client = get_openai_client()
    completion = client.chat.completions.create(
        model=model_version,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    )
    return completion.choices[0].message.content


def GPT4V(image_path, prompt, model_version="gpt-4o-mini"):
    model_version = model_version or "gpt-4o-mini"
    client = get_openai_client()
    base64_image = encode_image(image_path)

    response = client.chat.completions.create(
        model=model_version,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": prompt,
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_image}"
                        },
                    },
                ],
            }
        ],
    )

    return response.choices[0]


def get_image_files(directory):
    image_files = [
        os.path.join(directory, f)
        for f in os.listdir(directory)
        if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    ]

    image_files.sort(
        key=lambda x: int(re.search(r'(\d+)', os.path.basename(x)).group(1))
        if re.search(r'(\d+)', os.path.basename(x)) else os.path.basename(x)
    )

    return image_files




