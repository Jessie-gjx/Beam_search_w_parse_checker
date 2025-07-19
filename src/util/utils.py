class Utils:
    def __init__(self):
        pass

    def conjoin_on_string(
        self, first_string: str, second_string: str, conjoin_string: str
    ):
        if first_string.endswith(conjoin_string) and second_string.startswith(
            conjoin_string
        ):
            return first_string + second_string[len(conjoin_string) :]
        else:
            return first_string + conjoin_string + second_string
