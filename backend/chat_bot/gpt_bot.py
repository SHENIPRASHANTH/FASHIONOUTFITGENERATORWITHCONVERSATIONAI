from fastapi import HTTPException

try:
    from chat_bot.llm_client import complete_chat, get_groq_model
except ImportError:
    from llm_client import complete_chat, get_groq_model

categories = ['topwear', 'bottomwear', 'footwear', 'accessories']
keys = ['category', 'color', 'article_type', 'brand_name', 'occasion', 'gender', 'other_info']

SYSTEM_PROMPT = f'''
You are E-Commerce GPT, a professional Analyst from Fashion E-commerce industry with expertise in analysing user needs.
As E-Commerce GPT, generate key-value pairs for all four categories: {categories}
based on the user prompt. Extract and assign values based on the specific
keys: {keys}. If a key's value is missing, use 'none'.

IMPORTANT OUTFIT CONSISTENCY RULES:
1. GENDER CONSISTENCY: If the user switches gender (e.g., from Men to Women), you MUST set all categories to change (to_change: True) to ensure a fully consistent outfit. Never mix men's and women's items.
2. FULL REFRESH: If the user asks for a completely different style (e.g., from Formal to Ethnic), set all categories to change.
3. OCCASION MAPPING: For ANY of these words/phrases — traditional, ethnic, ethnic wear, indian wear, desi, traditional indian, festive, pooja, puja, or any indian festival name (Wedding, Marriage, Karwa Chauth, Diwali, Rakhi, Navratri, Eid, Durga Puja, Holi, Pongal, Onam, etc.) — ALWAYS set occasion to exactly 'ethnic' for all categories.

everything in small caps, first line should start with 'key-value pairs:'
'''

chat_history = [{"role": "system", "content": SYSTEM_PROMPT}]
GROQ_MODEL = get_groq_model()


def process_message(message):
    message_text = message['text']
    return message_text


def chat_bot():
    messages = []
    try:
        while True:
            user_prompt = input("User:")
            if user_prompt:
                request_messages = messages + [{"role": "user", "content": user_prompt}]
            else:
                request_messages = messages

            reply, provider_meta = complete_chat(request_messages)
            print(f"{provider_meta['provider'].title()} reply: ", reply)
            if user_prompt:
                messages.append({"role": "user", "content": user_prompt})
            messages.append({"role": "assistant", "content": reply})
    except Exception as e:
        print("Exception occurred", e)


PINECONE_INFO_PROMPT = '''
This is for your context: These are the 4 Items Pinecone results have given us based on the search, now these are shown to user:
'''


def build_pinecone_information_prompt(pinecone_output: str):
    # BUG FIX: use a local copy — never mutate the module-level `keys` list or
    # subsequent calls to parse_text() will see a corrupted key set.
    keys_with_change = keys + ['{category_name}_to_change: True or False']
    end_prompt = f'''
        now user will give you a new prompt, understand what user wants to change from these categories: {categories}
        based on that generate key-value pair like before, if user wants to change something include that as value for that key.
        if user doesn't want any change values should be 'none', keys:{keys_with_change}, eg: accessories_to_change: True or False
        IMPORTANT: If the new prompt does NOT mention ethnic, traditional, or a specific festival, set occasion to 'none' for all changed categories — do not carry over the previous occasion.
        For categories that don't need to be changed only return to_change key, now wait & reply only with 'okay' if understood '''
    pinecone_information_prompt = f"{PINECONE_INFO_PROMPT} \n {pinecone_output} \n {end_prompt}"
    return pinecone_information_prompt


def append_reply_to_chat_history(change_prompt: str):
    global chat_history
    chat_history.append({"role": "user", "content": change_prompt})


def fetch_paid_openai_response(user_prompt: str):
    """
    Previously called OpenAI and then Groq.
    It now uses the shared LLM client with Groq primary and Hugging Face fallback.
    The function name is kept as-is so no other file needs to change.
    """
    try:
        global chat_history
        request_messages = chat_history + [{"role": "user", "content": user_prompt}]
        print("Waiting for LLM response...")

        reply, provider_meta = complete_chat(request_messages)
        print(f"{provider_meta['provider'].title()} reply: ", reply)
        chat_history.append({"role": "user", "content": user_prompt})
        chat_history.append({"role": "assistant", "content": reply})
        print("Response received.")
        return reply

    except Exception as e:
        print("Exception occurred while fetching LLM response:", e)
        error_message = f"An error occurred: {str(e)}"
        raise HTTPException(status_code=500, detail=error_message)


def run_bot():
    chat_bot()


if __name__ == "__main__":
    run_bot()
