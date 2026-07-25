from langchain_core.language_models import BaseLanguageModel
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser


from typing import Union, Optional

from app.backend.src.models import get_initialized_model
from app.backend.src.prompts.getter import get_prompt_from_local_filename

def get_simple_call_chain(
    prompt_filename,
    model_name,
    max_output_tokens,
    temperature,
    top_p,
    top_k,
    project_id: str = None,
) -> Union[BaseLanguageModel]:
    prompt_template_str = get_prompt_from_local_filename(prompt_filename)
    model = get_initialized_model(
        model_name=model_name,
        max_output_tokens=max_output_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        project_id=project_id,
    )

    return PromptTemplate.from_template(prompt_template_str) | model | StrOutputParser()