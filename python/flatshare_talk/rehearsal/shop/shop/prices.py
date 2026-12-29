def cents(text):
    """'12.50' as 1250."""
    whole, _, part = text.strip().lstrip("$").partition(".")
    return int(whole or 0) * 100 + int((part + "00")[:2])


def show(value):
    """1250 as '$12.50'."""
    return f"${value // 100}.{value % 100:02d}"
