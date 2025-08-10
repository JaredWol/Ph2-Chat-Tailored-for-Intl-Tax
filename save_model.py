from transformers import AutoModelForCausalLM, AutoTokenizer

# Original location (where the model was saved during training)
old_path = "C:/Users/jared/AppData/Local/Programs/Microsoft VS Code/tax_phi1_5_finetuned"

# New location you want to save it
new_path = "C:/Users/jared/Phi2_tax_finetune/tax_phi1_5_finetuned"

model = AutoModelForCausalLM.from_pretrained(old_path)
tokenizer = AutoTokenizer.from_pretrained(old_path)

model.save_pretrained(new_path)
tokenizer.save_pretrained(new_path)

print(f"✅ Model saved successfully to: {new_path}")
