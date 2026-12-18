"""Chat locally with a trained merged model or its unmodified base for comparison."""
import argparse
from pathlib import Path
from train_model import MODELS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", type=Path)
    source.add_argument("--base", choices=MODELS)
    p.add_argument("--device", choices=("auto", "cpu"), default="auto")
    p.add_argument("--prompt", help="Single test prompt instead of interactive chat")
    args = p.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if args.model and not (args.model / "config.json").is_file():
        raise ValueError("Use a merged model directory")
    model_id = str(args.model.resolve()) if args.model else MODELS[args.base]
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=False,
                                                use_safetensors=True, attn_implementation="eager",
                                                torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device)
    model.eval()
    history = []
    while True:
        try:
            prompt = args.prompt if args.prompt is not None else input("You (or /quit): ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if prompt == "/quit":
            break
        if not prompt:
            if args.prompt is not None:
                break
            continue
        if prompt == "/reset":
            history.clear()
            continue
        messages = history[-8:] + [{"role": "user", "content": prompt}]
        encoded = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                                tokenize=True, return_dict=True,
                                                return_tensors="pt").to(device)
        with torch.inference_mode():
            output = model.generate(**encoded, max_new_tokens=160, do_sample=False,
                                    pad_token_id=tokenizer.eos_token_id)
        answer = tokenizer.decode(output[0, encoded["input_ids"].shape[-1]:], skip_special_tokens=True)
        print("AI:", answer.strip())
        if args.prompt is not None:
            break
        history = messages + [{"role": "assistant", "content": answer.strip()}]


if __name__ == "__main__":
    main()
