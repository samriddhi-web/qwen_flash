"""
Conditional chat formatting for Qwen3.8-Flash-Next.
Preserves the prompt structure used by the original conditional repository.
"""

def format_chat_prompt(tokenizer, prompt, properties=None, targets=None):
    def get_property_names(value):
        if isinstance(value, dict):
            items = value.keys()
        elif isinstance(value, str):
            items = [value]
        elif isinstance(value, (list, tuple, set)):
            items = value
        else:
            items = []

        return {
            str(item).strip().lower()
            for item in items
            if str(item).strip()
        }

    names = (
        get_property_names(properties)
        | get_property_names(targets)
    )

    supported = {"logp", "tpsa", "sas", "qed"}
    unknown = names - supported

    if not names or unknown:
        raise ValueError(
            f"Unsupported or missing molecular properties: "
            f"{sorted(unknown or names)}"
        )

    labels = {
        "logp": "LogP",
        "tpsa": "TPSA",
        "sas": "SAS",
        "qed": "QED",
    }

    requested = ", ".join(
        labels[prop]
        for prop in ("logp", "tpsa", "sas", "qed")
        if prop in names
    )

    system_prompt = (
        "You are an expert computational chemist specializing in "
        "conditional molecular generation. "
        "This is a ZERO-SHOT task. No demonstrations, examples, or "
        "reference molecules are provided. "
        f"Generate exactly ONE chemically plausible molecule satisfying "
        f"the requested molecular properties: {requested}. "
        "Prioritize matching every requested numerical target while "
        "maintaining valid molecular structure. "
        "Return only one SMILES string. Do not include explanations, "
        "labels, Markdown fences, or multiple candidates."
    )

    messages = [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": prompt,
        },
    ]

    if getattr(tokenizer, "chat_template", None):
        formatted = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return formatted, False

    return system_prompt + "\n\n" + prompt, True