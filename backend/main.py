from pydantic import BaseModel


class UserPromptInput(BaseModel):
    user_prompt: str


from utils.data_loader import get_product_dataset

# Trigger initial dataset loading at startup
PRODUCT_DATASET, PRODUCT_NAME_LOOKUP = get_product_dataset()

from pre_process_hard_filters import get_outfit_from_prompt, pre_process_filters
from fastapi import FastAPI, APIRouter, HTTPException
from conversation_router import build_chat_response, classify_prompt, normalize_prompt

endpoint_router = APIRouter()
app = FastAPI()

app.include_router(endpoint_router)

OUTFIT_HISTORY = []
LAST_OUTFIT_INDEX = None
PROMPT_OUTFIT_MEMORY = {}

user_purchase_csv = "dataset/user_history_data/gwen_2.csv"
from chat_bot.gpt_bot import chat_history, SYSTEM_PROMPT


@endpoint_router.get("/reset_chat")
def reset_chat():
    global OUTFIT_HISTORY, LAST_OUTFIT_INDEX, PROMPT_OUTFIT_MEMORY
    OUTFIT_HISTORY.clear()
    LAST_OUTFIT_INDEX = None
    PROMPT_OUTFIT_MEMORY.clear()

    chat_history.clear()
    chat_history.append({"role": "system", "content": SYSTEM_PROMPT})
    print("Chat Reset")
    print("New Length of current history is:", len(chat_history))
    return {"message": "Chat reset was successful"}


OCCASSION = None


def get_occasion_from_prompt(user_prompt):
    from utils.festivals import festival_array


def _empty_prompt_memory():
    return {
        "topwear": set(),
        "bottomwear": set(),
        "footwear": set(),
        "accessories": set(),
    }


def _item_identity(item):
    item = item or {}
    item_id = str(item.get("id", "")).strip()
    if item_id:
        return f"id:{item_id}"

    product_name = normalize_prompt(item.get("product_display_name", ""))
    if product_name:
        return f"name:{product_name}"

    return ""


def _get_excluded_ids_for_prompt(prompt_key):
    stored = PROMPT_OUTFIT_MEMORY.get(prompt_key) or _empty_prompt_memory()
    return {category: sorted(item_ids) for category, item_ids in stored.items()}


def _remember_outfit_for_prompt(prompt_key, outfit):
    memory = PROMPT_OUTFIT_MEMORY.setdefault(prompt_key, _empty_prompt_memory())
    categories = ["topwear", "bottomwear", "footwear", "accessories"]
    for category, item in zip(categories, outfit):
        identity = _item_identity(item)
        if identity:
            memory[category].add(identity)


@endpoint_router.post("/get_outfit")
def get_outfit(user_prompt_object: UserPromptInput):
    global OUTFIT_HISTORY, user_purchase_csv, LAST_OUTFIT_INDEX
    user_prompt = user_prompt_object.user_prompt

    try:
        prompt_type = classify_prompt(
            user_prompt, has_outfit_context=LAST_OUTFIT_INDEX is not None
        )
        print("Prompt type:", prompt_type)
        print("Length of current history is:", len(chat_history))

        if prompt_type == "chat":
            return {
                "response_type": "chat",
                "message": build_chat_response(user_prompt),
                "outfit": None,
            }

        if prompt_type == "new_outfit" or LAST_OUTFIT_INDEX is None:
            prompt_key = normalize_prompt(user_prompt)
            excluded_ids_by_category = _get_excluded_ids_for_prompt(prompt_key)
            print("Repeat-avoidance memory:", excluded_ids_by_category)
            outfit = get_outfit_from_prompt(
                user_prompt,
                user_purchase_csv,
                excluded_ids_by_category=excluded_ids_by_category,
            )
            _remember_outfit_for_prompt(prompt_key, outfit)
            response = {
                "response_type": "outfit",
                "message": "Here's a fresh outfit for you.",
                "outfit": outfit,
            }
            OUTFIT_HISTORY.append(response)
            LAST_OUTFIT_INDEX = len(OUTFIT_HISTORY) - 1
            return response

        if prompt_type == "modify_outfit":
            prev_outfit_index = LAST_OUTFIT_INDEX
            from handle_change_prompt import handle_change_prompt, handle_next_prompt

            handle_change_prompt(OUTFIT_HISTORY[prev_outfit_index])
            outfit = handle_next_prompt(user_prompt, prev_outfit_index)
            response = {
                "response_type": "outfit",
                "message": "I updated your outfit with the changes you asked for.",
                "outfit": outfit,
            }
            OUTFIT_HISTORY.append(response)
            LAST_OUTFIT_INDEX = len(OUTFIT_HISTORY) - 1
            return response

        return {
            "response_type": "chat",
            "message": build_chat_response(user_prompt),
            "outfit": None,
        }
    except Exception as e:
        error_message = f"An error occurred: {str(e)}"
        raise HTTPException(status_code=500, detail=error_message)


def main(user_prompt):
    user_purchase_csv = "dataset/user_history_data/gwen.csv"
    pinecone_filters, pinecone_queries, pinecone_queries_purchase = pre_process_filters(
        user_prompt, user_purchase_csv
    )
    print("pinecone_filters:", pinecone_filters)
    print("pinecone_queries", pinecone_queries)
    print("pinecone_queries_purchase", pinecone_queries_purchase)
    outfit = get_outfit_from_prompt(user_prompt, user_purchase_csv)
    print("\noutfit is: \n", outfit)


if __name__ == "__main__":
    while True:
        user_prompt = input("Enter outfit description:")
        if user_prompt == "":
            print("user prompt cannot be empty\n")
            continue

        main(user_prompt=user_prompt)
