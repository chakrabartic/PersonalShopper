from typing import List

from app.backend.src.chains.initial_router import get_initial_router_chain

def get_parameters():
    # Consider loading this configuration from an external system, like Firebase or Cloud Storage
    return {
        "project_id": "crp-sdx-cx-ia",
        # Initial Router
        "initial_router_prompt_filename": "initial_router.txt",
        "initial_router_model_name": "gemini-1.5-pro-preview-0409",  # text-bison@001
        "initial_router_max_output_tokens": "256",
        "initial_router_temperature": 0.2,
        "initial_router_top_p": 0.8,
        "initial_router_top_k": 40,
        # Hello Generator
        "hello_generator_prompt_filename": "hello_generator.txt",
        "hello_generator_model_name": "gemini-1.5-pro-preview-0409",  # "gemini-pro"
        "hello_generator_max_output_tokens": "1024",
        "hello_generator_temperature": 0.5,
        "hello_generator_top_p": 0.8,
        "hello_generator_top_k": 40,
        # Farewell Generator
        "farewell_generator_prompt_filename": "farewell_generator.txt",
        "farewell_generator_model_name": "gemini-1.5-pro-preview-0409",  # "gemini-pro"
        "farewell_generator_max_output_tokens": "1024",
        "farewell_generator_temperature": 0.5,
        "farewell_generator_top_p": 0.8,
        "farewell_generator_top_k": 40,
        # Fallback Generator
        "fallback_generator_prompt_filename": "fallback_generator.txt",
        "fallback_generator_model_name": "gemini-1.5-pro-preview-0409",  # "gemini-pro"
        "fallback_generator_max_output_tokens": "1024",
        "fallback_generator_temperature": 0.5,
        "fallback_generator_top_p": 0.8,
        "fallback_generator_top_k": 40,
    }

def respond(parameters: dict):
    # This would be a great place to load the conversation history


    # Manually loading conversation, this should be removed
    conversationHistory= []
    ##query = f'Usuario: {parameters["query"]}'
    query = parameters["query"]
    
    initial_router_chain = get_initial_router_chain(parameters=parameters)
    response = initial_router_chain.invoke({"conversation": conversationHistory, "query": query})
    return response