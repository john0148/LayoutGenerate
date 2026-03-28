#!/usr/bin/env python3
"""
predict_bboxes.py
-----------------
CLI entry point for BBoxPredictorAgent.

Usage example
-------------
python predict_bboxes.py \
    --background "background/Bien_Ba_Dong.png" \
    --prompt "at Bien Ba Dong, generate three persons..." \
    --objects-short 'book' 'handbag' 'yellow perfume bottle' 'blue perfume bottle' \
    --objects-person 'Person A' 'Person B' 'Person C'
"""

import argparse
import json
import sys

from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from QwenBBoxPredictor import BBoxPredictorAgent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict bounding boxes for objects/persons in a scene.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--background", required=True,
        help="Path to the background image.")
    parser.add_argument("--prompt", required=True,
        help="Natural language scene description with spatial cues.")
    parser.add_argument("--objects-short", nargs="+", default=[], metavar="OBJ",
        help="Prop/object labels to locate.")
    parser.add_argument("--objects-person", nargs="+", default=[], metavar="PERSON",
        help="Person labels to locate.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct",
        help="HuggingFace model ID or local path.")
    parser.add_argument("--max-new-tokens", type=int, default=1024,
        help="Max tokens to generate per inference call (default: 1024).")
    parser.add_argument("--mode", choices=["grouped", "combined"], default="grouped",
        help=(
            "grouped  -> two separate calls (persons first, props second).\n"
            "combined -> single call for all labels together."
        ),
    )
    parser.add_argument("--output", default=None,
        help="Optional path to save the JSON result (e.g. result.json).")
    return parser.parse_args()


def load_model(model_id: str):
    print(f"Loading model: {model_id} ...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id, torch_dtype="auto", device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(model_id)
    print("Model loaded.")
    return model, processor


def main() -> None:
    args = parse_args()

    if not args.objects_short and not args.objects_person:
        print("Error: provide at least one of --objects-short or --objects-person.")
        sys.exit(1)

    model, processor = load_model(args.model)
    agent = BBoxPredictorAgent(model, processor)

    # Run prediction
    if args.mode == "grouped" and args.objects_person and args.objects_short:
        result = agent.predict_grouped(
            image_path=args.background,
            prompt=args.prompt,
            objects_person=args.objects_person,
            objects_short=args.objects_short,
            max_new_tokens=args.max_new_tokens,
        )
    else:
        all_objects = args.objects_person + args.objects_short
        flat = agent.predict(
            image_path=args.background,
            prompt=args.prompt,
            objects=all_objects,
            max_new_tokens=args.max_new_tokens,
        )
        result = {
            "persons": {k: v for k, v in flat.items() if k in args.objects_person},
            "objects": {k: v for k, v in flat.items() if k in args.objects_short},
        }

    print("\n=== Predicted Bounding Boxes ===")
    print(json.dumps(result, indent=2, ensure_ascii=False))

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"\nResult saved to: {args.output}")


if __name__ == "__main__":
    main()
