def get_prompt_from_local_filename(filename: str):
    with open(f"app/backend/src/prompts/local/{filename}", "r") as f:
        prompt = f.read()
    return prompt

