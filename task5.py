from datasets import load_dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    TrainingArguments, 
    Trainer,
    DataCollatorForLanguageModeling
)

print("1. Loading the DistilGPT2 model and tokenizer...")
model_name = "distilgpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
# GPT2 doesn't have a padding token by default, so we set it to the End-Of-Sequence token
tokenizer.pad_token = tokenizer.eos_token 
model = AutoModelForCausalLM.from_pretrained(model_name)

print("2. Downloading the EmpatheticDialogues dataset...")
dataset = load_dataset("Ahren09/empathetic_dialogues")

# To save time and compute for this assignment, we will train on a small subset of 1000 examples
train_dataset = dataset['train'].select(range(10000))

print("3. Preprocessing and Tokenizing the data...")
def tokenize_function(examples):
    # We combine the situation (context) and the response (utterance) so the model learns how to reply
    texts = [f"User: {ctx}\nMentalBot: {utt}" for ctx, utt in zip(examples['context'], examples['utterance'])]
    return tokenizer(texts, padding="max_length", truncation=True, max_length=128)

tokenized_datasets = train_dataset.map(tokenize_function, batched=True)

# The data collator prepares the batches and creates the labels for language modeling
data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

print("4. Setting up the Hugging Face Trainer...")
training_args = TrainingArguments(
    output_dir="./mental_health_model",
    num_train_epochs=3, # Passes through the dataset 3 times
    per_device_train_batch_size=4,
    save_steps=500,
    logging_steps=50,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets,
    data_collator=data_collator,
)

print("5. Starting the fine-tuning process! (This might take a few minutes...)")
trainer.train()

print("6. Saving the newly trained empathetic model...")
trainer.save_model("./mental_health_bot_final")
tokenizer.save_pretrained("./mental_health_bot_final")

print("Training Complete! The model is saved in the './mental_health_bot_final' folder.")