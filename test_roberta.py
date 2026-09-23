from transformers import pipeline

classifier = pipeline(
    "text-classification",
    model="cardiffnlp/twitter-roberta-base-offensive",
)

texts = [
    "hi",
    "Hello, how are you?",
    "I hope you have a great day.",
    "You are such an idiot.",
    "You are stupid and nobody likes you.",
]

for text in texts:
    result = classifier(text)[0]
    print("=" * 60)
    print("TEXT :", text)
    print("LABEL:", result["label"])
    print("SCORE:", round(result["score"], 4))
