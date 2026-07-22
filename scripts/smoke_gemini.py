"""Smoke test: verify gemini-3.6-flash and gemini-3.5-flash-lite respond on Vertex AI."""

from google import genai

import config

client = genai.Client(
    vertexai=True, project=config.get_project_id(), location="global"
)
for model in ["gemini-3.6-flash", "gemini-3.5-flash-lite"]:
    resp = client.models.generate_content(
        model=model,
        contents="Translate to Hungarian: 'The sky is blue.' Reply with only the translation.",
    )
    print(model, "->", resp.text.strip())
