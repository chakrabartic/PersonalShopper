from langchain_core.runnables import RunnableLambda

from app.backend.src.chains.base.simple_call import get_simple_call_chain
from app.backend.src.chains.hello_generator_chain import get_hello_generator_chain
from app.backend.src.chains.farewell_generator_chain import get_farewell_generator_chain
from app.backend.src.chains.fallback_generator_chain import get_fallback_generator_chain

def _get_initial_router_model_call_chain(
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

def get_initial_router_chain(parameters):
    initial_router_model_call_chain = _get_initial_router_model_call_chain(
        prompt_filename=parameters.get("initial_router_prompt_filename"),
        model_name=parameters.get("initial_router_model_name"),
        max_output_tokens=parameters.get("initial_router_max_output_tokens"),
        temperature=parameters.get("initial_router_temperature"),
        top_p=parameters.get("initial_router_top_p"),
        top_k=parameters.get("initial_router_top_k"),
        project_id=parameters.get("project_id")
    )

    # Define Hello Chain
    hello_intent_chain = get_hello_generator_chain(
        prompt_filename=parameters.get("hello_generator_prompt_filename"),
        model_name=parameters.get("hello_generator_model_name"),
        max_output_tokens=parameters.get("hello_generator_max_output_tokens"),
        temperature=parameters.get("hello_generator_temperature"),
        top_p=parameters.get("hello_generator_top_p"),
        top_k=parameters.get("hello_generator_top_k"),
        project_id=parameters.get("project_id")
    )

    # Define Farewell Chain
    farewell_intent_chain = get_farewell_generator_chain(
        prompt_filename=parameters.get("farewell_generator_prompt_filename"),
        model_name=parameters.get("farewell_generator_model_name"),
        max_output_tokens=parameters.get("farewell_generator_max_output_tokens"),
        temperature=parameters.get("farewell_generator_temperature"),
        top_p=parameters.get("farewell_generator_top_p"),
        top_k=parameters.get("farewell_generator_top_k"),
        project_id=parameters.get("project_id")
    )

    # Define Fallback Chain
    fallback_intent_chain = get_fallback_generator_chain(
        prompt_filename=parameters.get("fallback_generator_prompt_filename"),
        model_name=parameters.get("fallback_generator_model_name"),
        max_output_tokens=parameters.get("fallback_generator_max_output_tokens"),
        temperature=parameters.get("fallback_generator_temperature"),
        top_p=parameters.get("fallback_generator_top_p"),
        top_k=parameters.get("fallback_generator_top_k"),
        project_id=parameters.get("project_id")
    )

    def route(info):
        intents = {
            "INTENCION_SALUDO": hello_intent_chain,
            "INTENCION_DESPEDIDA": farewell_intent_chain,
            "INTENCION_FALLBACK": fallback_intent_chain
        }
        # This variable has the intent returned by the LLM, if no match fallback is returned as default
        intent = info["intent"]
        return intents.get(intent, fallback_intent_chain)

    initial_router_chain = {
        "intent": initial_router_model_call_chain,
        "conversation": lambda x: x["conversation"],
    } | RunnableLambda(route)
    return initial_router_chain