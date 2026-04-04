from transformers import AutoTokenizer, AutoModelForCausalLM
import os

def download_model():
    try:
        if os.path.exists("./distilgpt2-local"):
            return
        model_name = "distilbert/distilgpt2"

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name)

        # Save to project root (or a folder)
        save_path = "./distilgpt2-local"

        # download model
        tokenizer.save_pretrained(save_path)
        model.save_pretrained(save_path)

    except Exception as e:

        print(f'Failed to Download Model {e}')


def load_local_model():
    load_path = "./distilgpt2-local"

    tokenizer = AutoTokenizer.from_pretrained(load_path)
    model = AutoModelForCausalLM.from_pretrained(load_path)

    return tokenizer, model

if __name__=="__main__":
    # download_model()

    tokenizer, model = load_local_model()

    input_text = "Pakistans capital is"

    inputs = tokenizer(input_text, return_tensors="pt")
    
    outputs =model.generate(
        **inputs,
        max_length=50,
        num_return_sequences=1,
        do_sample=True,
        temperature=0.7
    )


    
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    print(generated_text)

