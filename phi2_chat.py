import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import os
from pathlib import Path
import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List, Tuple

# Optional PEFT (for LoRA adapters)
try:
    from peft import PeftModel
    PEFT_AVAILABLE = True
except Exception:
    PEFT_AVAILABLE = False

# ========= CONFIG =========
DEFAULT_MODEL_DIR = r"C:\Users\jared\Phi2_tax_finetune\tax_phi1_5_finetuned"  # <-- change if needed
DEVICE = "cpu"   # set to "cuda" if you have a working GPU
DTYPE = torch.float32  # on GPU with bf16 support, you can use torch.bfloat16

SYSTEM = (
    "You are a concise assistant specialized in U.S. and international tax. "
    "Answer clearly. If unsure, say so. Cite relevant IRS pubs/sections when possible."
)

GEN_KW = dict(
    max_new_tokens=350,
    temperature=0.2,
    top_p=0.9,
    do_sample=True,
    repetition_penalty=1.05,
)

def detect_peft(model_dir: Path) -> bool:
    # crude detection: common adapter files found?
    for name in ["adapter_config.json", "adapter_model.bin", "adapter_model.safetensors"]:
        if (model_dir / name).exists():
            return True
    return False

def load_tokenizer_and_model(model_dir: Path):
    print(f"[load] model_dir = {model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False, trust_remote_code=True)

    # Try base load first
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            torch_dtype=DTYPE,
            device_map="auto" if DEVICE == "cuda" else None,
        )
        if DEVICE == "cuda":
            model.to("cuda")
        return tokenizer, model
    except Exception as e:
        # If that fails and we have PEFT adapters, try to infer a base model parent
        if PEFT_AVAILABLE and detect_peft(model_dir):
            # Heuristics: parent folder named "base" or a sibling path specified in a text file
            # Fallback: ask user to pass --base
            raise RuntimeError(
                "Direct load failed and LoRA adapters detected. "
                "Re-run with: --base <BASE_MODEL_PATH_OR_ID> to load base + adapters."
            ) from e
        raise

def load_with_peft(base_dir_or_id: str, adapter_dir: Path):
    if not PEFT_AVAILABLE:
        raise RuntimeError("peft not installed. pip install peft")
    tokenizer = AutoTokenizer.from_pretrained(base_dir_or_id, use_fast=False, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(
        base_dir_or_id,
        torch_dtype=DTYPE,
        device_map="auto" if DEVICE == "cuda" else None,
    )
    model = PeftModel.from_pretrained(base, adapter_dir)
    if DEVICE == "cuda":
        model.to("cuda")
    return tokenizer, model

def format_messages(history: List[Tuple[str, str]], user_msg: str) -> str:
    # Simple chat template with system preface; adjust to match your training format if needed.
    convo = [f"<s>[SYSTEM]\n{SYSTEM}\n[/SYSTEM]"]
    for (u, a) in history:
        convo.append(f"[USER]\n{u}\n[/USER]\n[ASSISTANT]\n{a}\n")
    convo.append(f"[USER]\n{user_msg}\n[/USER]\n[ASSISTANT]\n")
    return "\n".join(convo)

def generate(model, tokenizer, prompt: str) -> str:
    inputs = tokenizer(prompt, return_tensors="pt")
    if DEVICE == "cuda":
        inputs = {k: v.to("cuda") for k, v in inputs.items()}
    with torch.no_grad():
        out = model.generate(
            **inputs,
            **GEN_KW,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    text = tokenizer.decode(out[0], skip_special_tokens=True)
    # Try to clip to assistant part
    if "[ASSISTANT]" in text:
        text = text.split("[ASSISTANT]", 1)[-1].strip()
    return text

def run_cli(tokenizer, model):
    print("\nPhi-2 Tax Chat — type your question. Enter empty line to exit.\n")
    history: List[Tuple[str, str]] = []
    while True:
        user = input("You: ").strip()
        if not user:
            print("Bye!")
            break
        prompt = format_messages(history, user)
        answer = generate(model, tokenizer, prompt)
        print(f"\nModel: {answer}\n")
        history.append((user, answer))

def run_gradio(tokenizer, model, host="127.0.0.1", port=7860):
    import gradio as gr

    with gr.Blocks(title="Phi-2 Tax Chat") as demo:
        gr.Markdown("# Phi-2 Tax Chat\nAsk tax questions live. (Local only)")
        chat = gr.Chatbot(height=500)
        msg = gr.Textbox(placeholder="Ask a question…", label="Your message")
        clear = gr.Button("Clear")
        state = gr.State([])  # list of (user, assistant)

        def respond(user_msg, hist):
            hist = hist or []
            prompt = format_messages(hist, user_msg)
            ans = generate(model, tokenizer, prompt)
            hist.append((user_msg, ans))
            return hist, gr.update(value="")

        msg.submit(respond, [msg, state], [state, msg]).then(lambda h: h, state, chat)
        clear.click(lambda: ([], None), outputs=[state, chat])

    demo.queue()
    demo.launch(server_name=host, server_port=port, inbrowser=True, share=False)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL_DIR, help="Path to fine-tuned model (or adapter dir)")
    ap.add_argument("--base", default=None, help="Base model path/ID if using LoRA adapters")
    ap.add_argument("--ui", choices=["gradio", "cli"], default="gradio", help="UI mode")
    args = ap.parse_args()

    model_path = Path(args.model)

    if args.base:
        tokenizer, model = load_with_peft(args.base, model_path)
    else:
        tokenizer, model = load_tokenizer_and_model(model_path)

    if args.ui == "gradio":
        run_gradio(tokenizer, model)
    else:
        run_cli(tokenizer, model)

if __name__ == "__main__":
    main()
