from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import re 
print("Loading your fine-tuned Mental Health Bot...")
model_path = "./mental_health_bot_final"

# Load the tokenizer and model you just trained!
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path)

# Move to GPU if available, otherwise use CPU
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)



def chat_with_bot(user_query):
    prompt = f"User: {user_query}\nMentalBot:"
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    
    outputs = model.generate(
        **inputs, 
        max_new_tokens=60, # Dialed back down slightly
        temperature=0.4,   
        pad_token_id=tokenizer.eos_token_id,
        do_sample=True,
        repetition_penalty=1.3 
    )
    
    full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    reply = full_response.split("MentalBot:")[-1].strip()
    
    # Fix the Facebook data artifact
    clean_reply = reply.replace("_comma", ",")
    
    # Smart cutoff: keep exactly the first two sentences so it doesn't ramble
    sentences = re.split(r'(?<=[.!?]) +', clean_reply)
    final_reply = " ".join(sentences[:2]).strip()
    
    # Fallback just in case it forgets to use punctuation
    if not final_reply:
        final_reply = clean_reply.split('\n')[0].strip()
        
    return final_reply

if __name__ == "__main__":
    print("\n🩺 MentalBot: Hello! I am here to listen. How are you feeling today? (Type 'quit' to exit)")
    print("-" * 50)

    while True:
        user_input = input("You: ")
        
        if user_input.lower() in ['quit', 'exit', 'stop']:
            print("🩺 MentalBot: Take care! Goodbye.")
            break
            
        answer = chat_with_bot(user_input)
        print(f"\n🩺 MentalBot: {answer}\n")
        print("-" * 50)