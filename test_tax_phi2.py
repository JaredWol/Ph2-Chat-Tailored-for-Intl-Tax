from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# Load your fine-tuned model
model_id = "tax_phi2_finetuned"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model     = AutoModelForCausalLM.from_pretrained(model_id).to(
               "cuda" if torch.cuda.is_available() else "cpu"
            )

# A sample finance-tax prompt
prompt = "What is the purpose of an Advance Pricing Agreement?"
inputs = tokenizer(
    f"### Question:\n{prompt}\n\n### Answer:\n",
    return_tensors="pt"
).to(model.device)

# Generate and print the answer
output = model.generate(**inputs, max_new_tokens=100)
print(tokenizer.decode(output[0], skip_special_tokens=True))
