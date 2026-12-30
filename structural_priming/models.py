"""Model loading (TransformerLens `HookedTransformer` wrappers around HF checkpoints)."""

import torch
from transformer_lens import HookedTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_hooked_transformer_model(model_name):#model
    if 'llama' in model_name:
        import os
        from huggingface_hub import login
        hf_token = os.environ.get("HF_TOKEN")
        if not hf_token:
            raise RuntimeError("Set the HF_TOKEN environment variable to load Llama models.")
        login(token=hf_token, add_to_git_credential=True)


        if '1b' in model_name:
            model_id ="meta-llama/Llama-3.2-1B"# "meta-llama/Meta-Llama-3-8B-Instruct"
        elif '8b' in model_name:
            model_id ="meta-llama/Meta-Llama-3-8B-Instruct"
        elif '3b' in model_name:
            model_id ='meta-llama/Llama-3.2-3B'

        tokenizer = AutoTokenizer.from_pretrained(model_id)
        hf_model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        # Pass the already-loaded hf_model through so HookedTransformer.from_pretrained
        # doesn't re-download/re-load the model itself -- its internal HF load uses a
        # `dtype=` kwarg that older `transformers` releases don't accept (raises
        # "unexpected keyword argument 'dtype'"), so reusing our own load sidesteps that.
        model = HookedTransformer.from_pretrained(model_id, hf_model=hf_model, device="cpu", fold_ln=False, center_writing_weights=False, center_unembed=False)

        model = model.to("cuda" if torch.cuda.is_available() else "cpu")
    elif 'bgpt' in model_name.lower() or 'b-gpt' in model_name.lower():
        # B-GPT (bilingual en/nl or en/es GPT-2-architecture model). TransformerLens doesn't know this model
        # (different vocab size / n_ctx than gpt2), so build the HookedTransformerConfig by hand
        # and convert the HF weights with the GPT-2 converter.
        from structural_priming.model_config import BGPT_REVISION, bgpt_hf_id
        BGPT_HF_ID = bgpt_hf_id(model_name)
        from transformer_lens import HookedTransformerConfig
        from transformer_lens.pretrained.weight_conversions import convert_gpt2_weights

        tokenizer = AutoTokenizer.from_pretrained(BGPT_HF_ID, revision=BGPT_REVISION)
        # This tokenizer's post-processor wraps every text in [CLS]...[SEP] (ids 50000/50001), which
        # would put a [SEP] at the END of each prompt and ruin next-token measurements. Drop it: the
        # tokenizer then behaves like GPT-2's (no specials) and TL's to_tokens(prepend_bos=True)
        # prepends the BOS (id 50000) itself.
        if getattr(tokenizer, "_tokenizer", None) is not None:
            tokenizer._tokenizer.post_processor = None
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        hf_model = AutoModelForCausalLM.from_pretrained(BGPT_HF_ID, revision=BGPT_REVISION, torch_dtype=torch.float32)
        hc = hf_model.config
        cfg = HookedTransformerConfig(
            n_layers=hc.n_layer, d_model=hc.n_embd, n_ctx=hc.n_positions,
            d_head=hc.n_embd // hc.n_head, n_heads=hc.n_head, d_mlp=hc.n_inner or 4 * hc.n_embd,
            d_vocab=hc.vocab_size, act_fn="gelu_new", normalization_type="LN",
            original_architecture="GPT2LMHeadModel", positional_embedding_type="standard",
            tokenizer_name=BGPT_HF_ID, default_prepend_bos=True,
        )
        model = HookedTransformer(cfg, tokenizer=tokenizer)
        model.load_and_process_state_dict(
            convert_gpt2_weights(hf_model, cfg),
            fold_ln=False, center_writing_weights=False, center_unembed=False,
            fold_value_biases=False, refactor_factored_attn_matrices=False,
        )
        # TL re-instantiates its own copy of the tokenizer (with add_bos_token=True), which restores
        # the [CLS]/[SEP] post-processor -- strip it there too, and tell TL the tokenizer no longer
        # prepends BOS itself, so to_tokens(prepend_bos=True) prepends the BOS string manually.
        for tk in {id(model.tokenizer): model.tokenizer, id(tokenizer): tokenizer}.values():
            if getattr(tk, "_tokenizer", None) is not None:
                tk._tokenizer.post_processor = None
        model.cfg.tokenizer_prepends_bos = False
        model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
        del hf_model
    elif 'gpt' in model_name:
        
        name = model_name.lower()
    
        # Map your input to HF + TransformerLens ids
        gpt2_map = {
            'gpt2-xl':      ('gpt2-xl',     'gpt2-xl'),
            'gpt2-large':   ('gpt2-large',  'gpt2-large'),
            'gpt2-medium':  ('gpt2-medium', 'gpt2-medium'),
            'distilgpt2':   ('distilgpt2',  None),          # TL doesn't have distilgpt2
            'gpt2-small':   ('gpt2',        'gpt2-small'),  # alias
            'gpt2':         ('gpt2',        'gpt2-small'),
        }
        key = next((k for k in gpt2_map if k in name), 'gpt2')
        hf_id, tl_id = gpt2_map[key]
    
        # HF load (always available)
        tokenizer = AutoTokenizer.from_pretrained(hf_id, use_fast=True)
        if tokenizer.pad_token_id is None:
            # GPT-2 doesn't define a pad token; use EOS as PAD to avoid warnings
            tokenizer.pad_token = tokenizer.eos_token
    
        hf_model = AutoModelForCausalLM.from_pretrained(
            hf_id,
            torch_dtype="auto",
            device_map="auto"
        )
        # Make sure generation doesn't complain about missing pad_token_id
        hf_model.config.pad_token_id = tokenizer.pad_token_id
    
        # Prefer a TransformerLens model for analysis if available; fall back to HF
        try:
            if tl_id is not None:
                tl_model = HookedTransformer.from_pretrained(
                    tl_id,
                    hf_model=hf_model,
                    device="cpu",
                    fold_ln=False,
                    center_writing_weights=False,
                    center_unembed=False,
                )
                tl_model = tl_model.to("cuda" if torch.cuda.is_available() else "cpu")
                model = tl_model
            else:
                model = hf_model
        except Exception as e:
            import warnings
            warnings.warn(f"TransformerLens load failed for {tl_id}; using HF model. Reason: {e}")
            model = hf_model


        
    elif 'Qwen' in model_name:
        if '1.5' in model_name:
            model_name = 'Qwen/Qwen2-1.5B-Instruct'
        elif '0.5' in model_name:
            model_name = 'Qwen/Qwen2-0.5B'
        hf_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map="auto"
        )
        tokenizer = AutoTokenizer.from_pretrained(model_name)

        model = HookedTransformer.from_pretrained(model_name, hf_model=hf_model, device="cpu", fold_ln=False, center_writing_weights=False, center_unembed=False)

        model = model.to("cuda" if torch.cuda.is_available() else "cpu")
    elif 'bloom' in model_name:
        model_name = 'bigscience/bloom-560m'
        hf_model = AutoModelForCausalLM.from_pretrained(
              model_name,
              torch_dtype="auto",
              device_map="auto"
          )#
        tokenizer = AutoTokenizer.from_pretrained(model_name)

        model = HookedTransformer.from_pretrained(model_name, hf_model=hf_model, device="cpu", fold_ln=False, center_writing_weights=False, center_unembed=False)

        model = model.to("cuda" if torch.cuda.is_available() else "cpu")
    else:
        print("MODEL NAME not configured in our code")
    return model,tokenizer
