#!/usr/bin/env python3
"""
NeuralForge Text Generation Script

Usage:
    python generate.py --checkpoint checkpoints/tiny.pt --prompt "The "
    python generate.py --checkpoint checkpoints/tiny.pt --interactive
"""

import argparse
import os
import random
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Generated text can contain characters the console codepage cannot encode
# (U+FFFD from a truncated multi-byte sequence, smart quotes carried in from
# the corpus). Degrade those instead of dying with UnicodeEncodeError after
# the model has already done the work.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

from neuralforge.core import NeuralForge, resolve_dtype
from neuralforge.tokenizer import BPETokenizer
from neuralforge.tokenizer.char_tokenizer import CharTokenizer
from neuralforge.chat import CHAT_PROMPT_TMPL, decode_reply


def main():
    parser = argparse.ArgumentParser(description='Generate text with NeuralForge')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--tokenizer', type=str, default=None,
                       help='Path to tokenizer (default: checkpoint_dir/tokenizer.pkl)')
    parser.add_argument('--prompt', type=str, default="The ",
                       help='Prompt for text generation')
    parser.add_argument('--max-tokens', type=int, default=200,
                       help='Maximum tokens to generate')
    parser.add_argument('--temperature', type=float, default=0.8,
                       help='Sampling temperature')
    parser.add_argument('--top-k', type=int, default=50,
                       help='Top-k sampling')
    parser.add_argument('--top-p', type=float, default=None,
                       help='Top-p (nucleus) sampling threshold, e.g. 0.9')
    parser.add_argument('--repetition-penalty', type=float, default=1.0,
                       help='Penalty for repeating tokens (>1.0 discourages repetition)')
    parser.add_argument('--interactive', action='store_true',
                       help='Interactive mode')
    parser.add_argument('--seed', type=int, default=None,
                       help='Random seed for reproducible generation')
    parser.add_argument('--dtype', type=str, default='fp16',
                       choices=['auto', 'fp32', 'fp16', 'bf16'],
                       help='Weight/activation precision for inference. fp16 halves VRAM '
                            'with no measurable output change (default: fp16). "auto" keeps '
                            'the checkpoint dtype, which is fp32 for older files. bf16 is the '
                            'safer of the two halves - more mantissa range, less precision.')
    parser.add_argument('--stop-at-newline', action='store_true',
                       help='Cut the reply at the first blank line. For a checkpoint '
                            'taught with answers terminated by "\\n\\n" - the separator '
                            'the chat corpus actually contains. This tokenizer has no '
                            '<eos> token (encode("<eos>") is four character tokens and '
                            'decode([2]) is empty), so generation cannot be halted by '
                            'an id and has to be cut at real text instead.')
    parser.add_argument('--kv-dtype', type=str, default='auto',
                       choices=['auto', 'fp32', 'fp16', 'bf16', 'int8'],
                       help='Precision/format of the KV cache. "auto" (default) follows '
                            '--dtype; "int8" quantizes K/V per-head to halve KV VRAM vs fp16.')
    parser.add_argument('--kv-offload', action='store_true',
                       help='Stream KV cache through pinned CPU RAM (Strata-style) for long context on tight VRAM.')
    parser.add_argument('--offload', action='store_true',
                       help='Strata-style tiered RAM/VRAM block offloading for models larger than GPU VRAM.')
    parser.add_argument('--speculative', action='store_true',
                       help='Enable exact prompt-lookup speculative decoding when temperature <= 0.')

    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        random.seed(args.seed)
    
    # GPU check
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available. This model requires an NVIDIA GPU.")
        sys.exit(1)
    
    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    device = torch.device("cuda")
    # Read onto the CPU on purpose. With map_location=device the whole fp32 state dict
    # lands on the GPU first and is then joined by the freshly-built model, so peak VRAM
    # during startup is roughly twice the model's final size. Loading on CPU and doing a
    # single .to(device, dtype) below means the model is the only resident tensor.
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    
    # Get config
    config = checkpoint['config']
    config.device = "cuda"

    # Precision. The KV dtype has to be set on the config BEFORE the model is built,
    # because each attention layer reads it in its constructor to size the cache.
    weight_dtype = resolve_dtype(args.dtype)
    if args.kv_dtype == 'int8':
        config.kv_dtype = 'int8'
    else:
        kv_dtype = weight_dtype if args.kv_dtype == 'auto' else resolve_dtype(args.kv_dtype)
        config.kv_dtype = None if kv_dtype is None else str(kv_dtype).replace('torch.', '')
    config.kv_offload = bool(args.kv_offload)
    
    # Load tokenizer. Published "<name>.pt" models embed the tokenizer, so it's
    # self-contained; otherwise fall back to a tokenizer.pkl beside the file.
    if args.tokenizer is None and checkpoint.get('tokenizer_obj') is not None:
        tokenizer = checkpoint['tokenizer_obj']
        print("  (embedded tokenizer)")
    else:
        tokenizer_path = args.tokenizer or os.path.join(
            os.path.dirname(args.checkpoint), 'tokenizer.pkl'
        )
        print(f"Loading tokenizer: {tokenizer_path}")
        import pickle
        with open(tokenizer_path, 'rb') as f:
            tok_data = pickle.load(f)
        if 'char_to_id' in tok_data:
            tokenizer = CharTokenizer.load(tokenizer_path)
            print("  (character-level tokenizer)")
        else:
            tokenizer = BPETokenizer.load(tokenizer_path)
            print("  (BPE tokenizer)")
    
    # Create model using config from checkpoint (has correct vocab_size)
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass
    model = NeuralForge(config)
    model.load_state_dict(checkpoint['model_state_dict'])
    if args.offload:
        if weight_dtype is not None:
            model.to(dtype=weight_dtype)
        model.enable_tier_offload(offload_experts=True).eval()
    else:
        model.to(device=device, dtype=weight_dtype).eval()

    # Report the precision actually in use - casting after .to(device) would need both
    # the fp32 and half copies resident at once, which is the spike this avoids.
    got_dtype = next(model.parameters()).dtype
    print(f"  weights {str(got_dtype).replace('torch.', '')}"
          + (f", KV cache {config.kv_dtype}" if config.kv_dtype else ", KV cache default"))

    # Stop generation at <eos> when the tokenizer defines one, so replies
    # don't run on past the end of the answer.
    eos_id = getattr(tokenizer, 'eos_id', None)
    
    print(f"\nModel loaded: {model.count_parameters():,} parameters")
    print(f"Device: {device}")
    print(f"{'='*60}\n")
    
    if args.interactive:
        # Interactive mode
        print("Interactive mode. Type your prompt and press Enter.")
        print("Type 'quit' to exit.\n")
        
        while True:
            try:
                prompt = input("You: ")
                if prompt.lower() in ['quit', 'exit', 'q']:
                    break
                
                if not prompt:
                    continue
                
                # Encode - format as a chat turn so the model responds in
                # the "Assistant: ..." style it was trained on.
                prompt_fmt = CHAT_PROMPT_TMPL.format(prompt=prompt)
                tokens = tokenizer.encode(prompt_fmt, add_special_tokens=False)
                x = torch.tensor([tokens], dtype=torch.long, device=device)
                
                # Generate
                with torch.inference_mode():
                    generated = model.generate(
                        x,
                        max_new_tokens=args.max_tokens,
                        temperature=args.temperature,
                        top_k=args.top_k,
                        top_p=args.top_p,
                        repetition_penalty=args.repetition_penalty,
                        eos_id=eos_id,
                        speculative=args.speculative,
                    )

                # Decode only the generated continuation (sliced by token
                # count, not by string prefix) and cut any leaked next turn.
                response = decode_reply(tokenizer, tokens, generated[0].tolist(),
                                       stop_at_blank_line=args.stop_at_newline)
                print(f"NeuralForge: {response}\n")
                
            except KeyboardInterrupt:
                print("\nExiting...")
                break
    else:
        # Single generation
        print(f"Prompt: {args.prompt}")
        print(f"{'-'*60}")
        
        # Encode
        tokens = tokenizer.encode(args.prompt, add_special_tokens=False)
        x = torch.tensor([tokens], dtype=torch.long, device=device)
        
        # Generate
        with torch.inference_mode():
            generated = model.generate(
                x,
                max_new_tokens=args.max_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                eos_id=eos_id,
                speculative=args.speculative,
            )

        # Decode
        text = tokenizer.decode(generated[0].tolist())
        # Clean up non-printable characters
        text = ''.join(c if c.isprintable() or c in '\n\r\t' else ' ' for c in text)
        print(f"Generated: {text}")


if __name__ == '__main__':
    main()
