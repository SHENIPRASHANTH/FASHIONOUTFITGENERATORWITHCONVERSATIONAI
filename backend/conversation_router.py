import random
import re


GREETING_WORDS = {
    "hi",
    "hii",
    "hiii",
    "hello",
    "hey",
    "heyy",
    "yo",
    "sup",
    "namaste",
}

OUTFIT_REQUEST_PHRASES = {
    "outfit",
    "what should i wear",
    "what do i wear",
    "help me dress",
    "dress me",
    "style me",
    "suggest clothes",
    "recommend clothes",
    "recommend an outfit",
    "need clothes",
    "want clothes",
    "need a look",
    "suggest a look",
    "recommend a look",
}

FASHION_CONTEXT_WORDS = {
    "casual",
    "office",
    "business",
    "traditional",
    "formal",
    "party",
    "wedding",
    "festive",
    "ethnic",
    "date",
    "brunch",
    "college",
    "vacation",
    "beach",
    "winter",
    "summer",
    "kurta",
    "lehenga",
    "shirt",
    "dress",
    "jeans",
    "heels",
    "sneakers",
}

MODIFICATION_HINTS = {
    "change",
    "swap",
    "replace",
    "instead",
    "make it",
    "different color",
    "different brand",
    "another color",
    "another option",
    "try a",
    "switch",
    "remove",
    "add",
}

FRESH_OUTFIT_HINTS = {
    "need outfit",
    "want outfit",
    "show outfit",
    "generate outfit",
    "suggest outfit",
    "recommend outfit",
    "new outfit",
    "another outfit",
}

CHAT_FALLBACKS = [
    "Hey! I'm here and ready to chat. Whenever you want styling help, say something like 'I need an outfit for office, men, smart casual'.",
    "Hi! I can chat with you normally, and I can also build outfits when you ask for one directly.",
    "Hey there! If you want fashion help, try something like 'I need an outfit for a traditional event for women'.",
]


def normalize_prompt(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", str(text or "").lower())
    return " ".join(cleaned.split())


def _contains_any(normalized_prompt: str, phrases: set[str]) -> bool:
    return any(phrase in normalized_prompt for phrase in phrases)


def looks_like_outfit_request(normalized_prompt: str) -> bool:
    if not normalized_prompt:
        return False

    if _contains_any(normalized_prompt, OUTFIT_REQUEST_PHRASES):
        return True

    fashion_verbs = {"wear", "style", "look", "dress", "clothes"}
    has_fashion_verb = any(word in normalized_prompt.split() for word in fashion_verbs)
    has_fashion_context = _contains_any(normalized_prompt, FASHION_CONTEXT_WORDS)
    return has_fashion_verb and has_fashion_context


def looks_like_modification_request(normalized_prompt: str) -> bool:
    return _contains_any(normalized_prompt, MODIFICATION_HINTS)


def looks_like_fresh_outfit_request(normalized_prompt: str) -> bool:
    return _contains_any(normalized_prompt, FRESH_OUTFIT_HINTS) or looks_like_outfit_request(normalized_prompt)


def classify_prompt(user_prompt: str, has_outfit_context: bool) -> str:
    normalized_prompt = normalize_prompt(user_prompt)
    if not normalized_prompt:
        return "chat"

    if looks_like_outfit_request(normalized_prompt):
        if has_outfit_context and looks_like_modification_request(normalized_prompt) and not _contains_any(normalized_prompt, FRESH_OUTFIT_HINTS):
            return "modify_outfit"
        return "new_outfit"

    if has_outfit_context and looks_like_modification_request(normalized_prompt):
        return "modify_outfit"

    return "chat"


def build_chat_response(user_prompt: str) -> str:
    normalized_prompt = normalize_prompt(user_prompt)
    words = set(normalized_prompt.split())

    if words & GREETING_WORDS:
        if "how are you" in normalized_prompt:
            return "Hey! I'm doing well. How are you? If you want, I can also style an outfit for you."
        return "Hey! How are you? I can chat normally, and whenever you want fashion help just ask me for an outfit."

    if "how are you" in normalized_prompt:
        return "I'm doing well, thanks for asking. How are you? If you want a look, just tell me the vibe, occasion, and men or women."

    if "who are you" in normalized_prompt:
        return "I'm Neytiri, your outfit assistant. I can chat with you and also generate outfits when you ask for one directly."

    if "what can you do" in normalized_prompt:
        return "I can chat casually, suggest full outfits, and update an outfit if you want to swap color, style, or occasion."

    if "thank" in normalized_prompt:
        return "Anytime! If you want, send me an outfit request and I'll style one for you."

    if "bye" in normalized_prompt or "goodbye" in normalized_prompt:
        return "See you soon! Come back anytime you want a fresh outfit."

    return random.choice(CHAT_FALLBACKS)
