# CAD editing LoRA · step 14,735

- Base model: [Qwen/Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8)
- Adapter: PEFT LoRA, rank 8, alpha 16. Load as `cad-tools` via the repository's serving script.
- Checkpoint: round 8, optimizer step 14,735. The public config replaces the training machine's local model path with the model identifier. The adapter tensors are unchanged.
- The tokenizer and chat template accompany the adapter. See [the upstream license](LICENSE). No base weights or optimizer states are included.
- Intended for research on STEP editing. Inspect and independently validate outputs before use.
