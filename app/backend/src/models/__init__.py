##from langchain_community.llms import VertexAI
from langchain_google_vertexai import VertexAI
from langchain_core.language_models import BaseLanguageModel
from langchain_core.runnables import RunnableLambda
from typing import Optional

AVAILABLE_MODELS = {
    "gemini-1.5-pro-preview-0409": VertexAI,
}

def get_model_class(model_name: str) -> BaseLanguageModel:
    return AVAILABLE_MODELS[model_name]

def get_initialized_model(
    model_name: str,
    max_output_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    location: str = "us-central1",
    project_id: Optional[str] = None,
):
    model_class = AVAILABLE_MODELS[model_name]
    return model_class(
        model_name=model_name,
        max_output_tokens=max_output_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        location=location,
        project=project_id,
    )