import json
from PIL import Image
import torch

try:
    from qwen_vl_utils import process_vision_info
    HAS_QWEN_VL_UTILS = True
except ImportError:
    HAS_QWEN_VL_UTILS = False

from utils import load_system_prompt, extract_json


# ─────────────────────────────────────────────────────────────────────────────
# Coordinate helpers
# ─────────────────────────────────────────────────────────────────────────────

def _norm_to_pixel(bbox: list[float], img_w: int, img_h: int) -> list[int]:
    """
    Convert Qwen-style normalised coords [0, 1000] → pixel coords.

    Qwen2.5-VL internally represents boxes as (x1, y1, x2, y2) in a 1000×1000
    normalised grid regardless of image resolution.
    """
    x1, y1, x2, y2 = bbox
    return [
        round(x1 / 1000 * img_w),
        round(y1 / 1000 * img_h),
        round(x2 / 1000 * img_w),
        round(y2 / 1000 * img_h),
    ]


def _clamp_bbox(bbox: list[int], img_w: int, img_h: int) -> list[int]:
    x1, y1, x2, y2 = bbox
    return [
        max(0, min(x1, img_w)),
        max(0, min(y1, img_h)),
        max(0, min(x2, img_w)),
        max(0, min(y2, img_h)),
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Main class
# ─────────────────────────────────────────────────────────────────────────────

class BBoxPredictorAgent:
    """
    Agent that predicts bounding boxes for a list of objects (persons and/or
    props) inside a background image, guided by a natural language prompt.

    The model reasons about the scene described in *prompt* and returns
    normalised [0, 1000] bounding boxes for every requested label.
    Results are converted to pixel coordinates before being returned.

    Parameters
    ----------
    model : Qwen2_5_VLForConditionalGeneration
        Pre-loaded model instance.
    processor : AutoProcessor
        Pre-loaded processor instance.
    """

    def __init__(self, model, processor):
        self.model = model
        self.processor = processor
        self.device = next(self.model.parameters()).device
        self.system_prompt = load_system_prompt("prompts/bbox_predictor_system.txt")
        print("BBoxPredictorAgent initialized with external model.")

    # ─────────────────────────────────────────────────────────────────────────
    # Message builder
    # ─────────────────────────────────────────────────────────────────────────

    def _build_user_message(
        self,
        image_path: str,
        prompt: str,
        objects: list[str],
    ) -> list[dict]:
        """
        Build the chat-template message list sent to the processor.

        The user block contains:
          - The background image
          - The scene prompt
          - The exhaustive list of object labels to locate

        The model is instructed to return a single JSON object mapping every
        label to its predicted bounding box in normalised [0, 1000] coordinates.
        """
        objects_str = json.dumps(objects, ensure_ascii=False)

        user_text = (
            f"Scene description:\n{prompt}\n\n"
            f"Objects to locate (you MUST return ALL of these): {objects_str}\n\n"
            "For each object, predict the bounding box that best fits its position "
            "and size within the scene described above.\n\n"
            "Return a JSON object where:\n"
            "  - Every key   = an object label (exactly as listed above)\n"
            "  - Every value = [x1, y1, x2, y2] in normalised coordinates "
            "ranging from 0 to 1000 (top-left origin)\n\n"
            "Important rules:\n"
            "  1. All 4 coordinates must be integers in [0, 1000].\n"
            "  2. x2 > x1 and y2 > y1.\n"
            "  3. Boxes must be non-overlapping where possible.\n"
            "  4. Use spatial cues from the prompt (top-left, bottom-right, etc.) "
            "to position boxes accurately.\n"
            "  5. If an object cannot be placed, still include its key with a "
            "best-guess box — never omit a label.\n"
        )

        return [
            {
                "role": "system",
                "content": self.system_prompt,
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": user_text},
                ],
            },
        ]

    # ─────────────────────────────────────────────────────────────────────────
    # Inference
    # ─────────────────────────────────────────────────────────────────────────

    def _run_inference(self, messages: list[dict], max_new_tokens: int) -> str:
        """Tokenise → generate → decode. Returns raw string output."""
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        if HAS_QWEN_VL_UTILS:
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
        else:
            img = Image.open(
                messages[1]["content"][0]["image"]
            ).convert("RGB")
            inputs = self.processor(
                text=[text],
                images=[img],
                padding=True,
                return_tensors="pt",
            ).to(self.device)

        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        trimmed = [
            out[len(inp):]
            for inp, out in zip(inputs.input_ids, generated_ids)
        ]
        return self.processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

    # ─────────────────────────────────────────────────────────────────────────
    # Post-processing
    # ─────────────────────────────────────────────────────────────────────────

    def _postprocess(
        self,
        raw_json: dict,
        objects: list[str],
        img_w: int,
        img_h: int,
    ) -> dict[str, list[int]]:
        """
        Validate, convert coords, fill missing labels.

        Steps
        -----
        1. Normalised [0-1000] → pixel coordinates.
        2. Clamp to image bounds.
        3. Fill any missing label with a centred 20% fallback box.
        4. Guarantee x2 > x1 and y2 > y1.
        """
        result: dict[str, list[int]] = {}

        for label in objects:
            raw_bbox = raw_json.get(label)

            if (
                isinstance(raw_bbox, (list, tuple))
                and len(raw_bbox) == 4
                and all(isinstance(v, (int, float)) for v in raw_bbox)
            ):
                pixel_bbox = _norm_to_pixel(list(raw_bbox), img_w, img_h)
                pixel_bbox = _clamp_bbox(pixel_bbox, img_w, img_h)

                x1, y1, x2, y2 = pixel_bbox
                if x2 <= x1:
                    x2 = min(x1 + 1, img_w)
                if y2 <= y1:
                    y2 = min(y1 + 1, img_h)
                result[label] = [x1, y1, x2, y2]
            else:
                # Fallback: centred box covering ~20% of image
                pw, ph = img_w // 5, img_h // 5
                cx, cy = img_w // 2, img_h // 2
                result[label] = [cx - pw, cy - ph, cx + pw, cy + ph]

        return result

    # ─────────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────────

    def predict(
        self,
        image_path: str,
        prompt: str,
        objects: list[str],
        max_new_tokens: int = 1024,
    ) -> dict[str, list[int]]:
        """
        Predict a bounding box for every label in *objects*.

        Parameters
        ----------
        image_path : str
            Path to the background image file.
        prompt : str
            Natural language scene description, including spatial cues for
            where each object/person should appear.
        objects : list[str]
            Exhaustive list of labels to locate.
            e.g. ["Person A", "Person B", "book", "handbag"]
        max_new_tokens : int, optional
            Maximum tokens to generate (default: 1024).

        Returns
        -------
        dict[str, list[int]]
            {label: [x1, y1, x2, y2]} in pixel coordinates.

        Example
        -------
        >>> result = agent.predict(
        ...     image_path="background/Bien_Ba_Dong.png",
        ...     prompt="at Bien Ba Dong, person A top-left holding a book ...",
        ...     objects=["Person A", "book"],
        ... )
        >>> result
        {"Person A": [45, 30, 310, 620], "book": [190, 280, 280, 390]}
        """
        img_w, img_h = Image.open(image_path).size
        messages = self._build_user_message(image_path, prompt, objects)
        raw_str = self._run_inference(messages, max_new_tokens)
        raw_json = extract_json(raw_str)
        return self._postprocess(raw_json, objects, img_w, img_h)

    def predict_grouped(
        self,
        image_path: str,
        prompt: str,
        objects_person: list[str],
        objects_short: list[str],
        max_new_tokens: int = 1024,
    ) -> dict[str, dict[str, list[int]]]:
        """
        Run two separate predict() calls — one for persons, one for props —
        and return a grouped result dict.

        Splitting into two calls helps the model focus:
        - Person boxes are large and spatially dominant.
        - Prop boxes are small and relative to person positions.

        Parameters
        ----------
        image_path : str
            Path to the background image.
        prompt : str
            Shared scene description used for both calls.
        objects_person : list[str]
            Person labels.   e.g. ["Person A", "Person B", "Person C"]
        objects_short : list[str]
            Prop labels.     e.g. ["book", "handbag", "yellow perfume bottle"]
        max_new_tokens : int, optional
            Maximum tokens per inference call (default: 1024).

        Returns
        -------
        {
            "persons": {label: [x1, y1, x2, y2], ...},
            "objects": {label: [x1, y1, x2, y2], ...},
        }
        All coordinates are in pixel space.
        """
        persons = self.predict(image_path, prompt, objects_person, max_new_tokens)
        objects = self.predict(image_path, prompt, objects_short, max_new_tokens)
        return {"persons": persons, "objects": objects}
