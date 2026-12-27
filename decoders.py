"""Decoding methods for text generation."""

from logger import get_logger, setup_logging, update_log_file

log = get_logger("decoders")


def decoding_options(method):
    """Return generation parameters for one supported decoding method.

    Args:
        method (str): Decoding method: ``"greedy"``, ``"beam"``, or
            ``"nucleus"``.

    Returns:
        dict[str, bool | int | float]: Parameters suitable for constructing a
        Transformers ``GenerationConfig``. Greedy uses deterministic
        single-beam decoding; beam uses three beams; nucleus samples with
        ``top_p=0.9`` and ``top_k=0``.

    Warns:
        The returned dictionary is a new mutable object; changing it does not
        change the defaults returned by later calls.

    Raises:
        ValueError: If ``method`` is not one of the supported names.
    """
    log.debug("🎛️ Resolving decoding method %s", method)
    if method == "greedy":
        log.debug("✅ Selected greedy decoding")
        return {"do_sample": False, "num_beams": 1}
    if method == "beam":
        log.debug("✅ Selected beam decoding")
        return {
            "do_sample": False,
            "num_beams": 3,
            "early_stopping": True,
            "length_penalty": 1.0,
        }
    if method == "nucleus":
        log.debug("✅ Selected nucleus decoding")
        return {
            "do_sample": True,
            "num_beams": 1,
            "temperature": 1.0,
            "top_p": 0.9,
            "top_k": 0,
        }
    log.error("❌ Unknown decoding method: %s", method)
    raise ValueError("Unknown decoding method")

