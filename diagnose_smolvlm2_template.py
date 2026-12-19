
from transformers import AutoProcessor

MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"

processor = AutoProcessor.from_pretrained(MODEL_ID)

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image"},
            {
                "type": "text",
                "text": (
                    "Classify the animal's visible behavior in this image. "
                    "Choose exactly one label from this list: Eating, Walking, "
                    "Resting, Aggressive, Attacking. "
                    "Return only the label, with no explanation."
                ),
            },
        ],
    },
    {
    "role": "assistant",
    "content": [
        {"type": "text", "text": "Eating"}
    ],
},
]

print("\n=== FORMATTED TRAINING CONVERSATION ===")
formatted = processor.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=False,
)
print(repr(formatted))

print("\n=== TOKENIZED TEXT TAIL ===")
tokens = processor.tokenizer.encode(
    formatted,
    add_special_tokens=False,
)
print(processor.tokenizer.decode(tokens[-40:], skip_special_tokens=False))

print("\n=== ASSISTANT GENERATION PROMPT ===")
prompt = processor.apply_chat_template(
    messages[:1],
    tokenize=False,
    add_generation_prompt=True,
)
print(repr(prompt))
