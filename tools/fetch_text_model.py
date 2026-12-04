#!/usr/bin/env python3
"""Download t5-small into data/hf_cache. Run on the LOGIN node (internet); compute nodes load it offline."""
import argparse


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="t5-small")
    ap.add_argument("--cache_dir", default="data/hf_cache")
    args = ap.parse_args()
    from transformers import AutoTokenizer, T5EncoderModel   # needs: pip install transformers sentencepiece
    AutoTokenizer.from_pretrained(args.model, cache_dir=args.cache_dir)
    T5EncoderModel.from_pretrained(args.model, cache_dir=args.cache_dir)
    # verify that offline loading works (this is how training/evaluation load it)
    AutoTokenizer.from_pretrained(args.model, cache_dir=args.cache_dir, local_files_only=True)
    T5EncoderModel.from_pretrained(args.model, cache_dir=args.cache_dir, local_files_only=True)
    print(f"{args.model} cached in {args.cache_dir} and loads with local_files_only=True")


if __name__ == "__main__":
    main()
