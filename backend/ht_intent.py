from transformers import pipeline

# Load once (global)
intent_classifier = pipeline(
    "text-classification",
    model="bhadresh-savani/distilbert-base-uncased-emotion"
)


def map_to_intent(label):
    mapping = {
        "joy": "party",
        "love": "date",
        "anger": "casual",
        "sadness": "comfort",
        "fear": "formal",
        "surprise": "trendy"
    }
    return mapping.get(label, "casual")
dataset = load_dataset('csv', data_files='main_dataset.csv')
    # 3. Setting the 'Retuning' parameters
training_args = TrainingArguments(
        output_dir="./fashion_intent_model",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        num_train_epochs=3,
        weight_decay=0.01,
        evaluation_strategy="epoch"
    )
def get_intent(text):
    result = intent_classifier(text)[0]
    
    label = result['label']
    confidence = result['score']
    
    intent = map_to_intent(label)
    
    return {
        "intent": intent,
        "confidence": confidence
    }