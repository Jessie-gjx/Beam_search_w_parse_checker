def get_model():
    if (
        "model" not in globals()
        or "tokenizer" not in globals()
        or "device" not in globals()
    ):
        from src.init_model import device, model, tokenizer
    return model, tokenizer, device


def test():
    return "sdf"
