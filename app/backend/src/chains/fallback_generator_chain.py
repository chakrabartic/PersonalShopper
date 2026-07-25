from app.backend.src.chains.base.simple_call import get_simple_call_chain

def get_fallback_generator_chain(
    prompt_filename,
    model_name,
    max_output_tokens,
    temperature,
    top_p,
    top_k,
    project_id=None,
):
    return get_simple_call_chain(
        prompt_filename=prompt_filename,
        model_name=model_name,
        max_output_tokens=max_output_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        project_id=project_id,
    )