from chat_bot.bot_choser import get_gpt_response
from chat_bot.gpt_for_everyone import fetch_gpt_response
from chat_bot.gpt_bot import build_pinecone_information_prompt
from chat_bot.gpt_bot import append_reply_to_chat_history, fetch_paid_openai_response
from utils.dict_lists import keys
from pre_process_hard_filters import get_outfit_selected
from main import OUTFIT_HISTORY, user_purchase_csv

def handle_change_prompt(outfit):
    from utils.process_outfit import extract_category_info
    category_info = extract_category_info(outfit)
    pinecone_prompt = build_pinecone_information_prompt(category_info)
    # append_reply_to_chat_history(pinecone_prompt)

    # response = fetch_paid_openai_response(pinecone_prompt)
    # response = fetch_gpt_response(pinecone_prompt)
    response = get_gpt_response(pinecone_prompt,paid=True)
    if response is None:
        print("Sever is down")
        return

    print(response)

# Keywords that indicate an ethnic/traditional style request
ETHNIC_KEYWORDS = [
    "traditional", "ethnic", "ethnic wear", "indian wear", "desi",
    "traditional indian", "festive", "pooja", "puja", "indian outfit",
    "wedding", "marriage", "karwa chauth", "diwali", "rakhi",
    "navratri", "eid", "durga puja", "holi", "pongal", "onam",
]

def handle_next_prompt(user_prompt: str, prev_outfit_index):

    # next_response = fetch_paid_openai_response(user_prompt)
    # next_response = fetch_gpt_response(user_prompt)
    next_response = get_gpt_response(user_prompt,paid=True)

    from prompt_insights import parse_text
    if next_response is None:
        print("Sever is down")
        return

    curr_categories = []
    category_dict_array = parse_text(next_response, keys=keys)

    # Gender Consistency Check: If gender changes from previous outfit, force all to change
    if prev_outfit_index is not None and prev_outfit_index < len(OUTFIT_HISTORY):
        prev_outfit = OUTFIT_HISTORY[prev_outfit_index].get('outfit', [])
        
        # Get previous gender (normalized to lowercase)
        prev_gender = next((item.get('gender').lower() for item in prev_outfit if item and item.get('gender') and item.get('gender').lower() != 'none'), 'none')
        
        # Get new gender from AI insights (normalized to lowercase)
        new_gender = next((d.get('gender').lower() for d in category_dict_array if d and d.get('gender') and d.get('gender').lower() != 'none'), 'none')
        
        # Hard override: Check prompt for explicit gender keywords
        prompt_lower = user_prompt.lower()
        if "men" in prompt_lower and "women" not in prompt_lower:
            new_gender = "men"
        elif "women" in prompt_lower:
            new_gender = "women"

        if new_gender != 'none' and prev_gender != 'none' and new_gender != prev_gender:
            print(f"DEBUG: Gender switch detected ({prev_gender} -> {new_gender}). Forcing full outfit refresh.")
            for d in category_dict_array:
                d['to_change'] = True

    # Occasion Reset Safety Net:
    # If the new prompt does NOT contain any ethnic/traditional keyword, clear the
    # occasion from all category dicts so the previous turn's ethnic context isn't
    # silently inherited via LLM chat history.
    prompt_lower = user_prompt.lower()
    is_ethnic_prompt = any(kw in prompt_lower for kw in ETHNIC_KEYWORDS)
    if not is_ethnic_prompt:
        print("DEBUG: No ethnic keyword in follow-up prompt — resetting occasion to 'none' for all categories.")
        for d in category_dict_array:
            if d and d.get('occasion') and d['occasion'] != 'none':
                print(f"  Clearing occasion '{d['occasion']}' from {d.get('category', '?')}")
                d['occasion'] = 'none'

    print("\n category_dict_array:", category_dict_array)

    for category_dict in category_dict_array:
        category = category_dict['category']
        to_change = category_dict.get('to_change', False)
        if to_change:
            curr_categories.append(category)
        else:
            curr_categories.append('none')


    # each category is a dictionary that contain a key called to_change
    # add it to curr_categories, if not present add 'none'
    outfit = get_outfit_selected(user_prompt, user_purchase_csv, curr_categories, category_dict_array)

    # loading last articles from history.
    for i, article_dict in enumerate(outfit):
        if article_dict is None:
            # load from history
            article_dict = OUTFIT_HISTORY[prev_outfit_index]['outfit'][i]
            outfit[i] = article_dict

    return outfit

