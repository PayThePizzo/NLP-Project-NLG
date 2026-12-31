"""Transformers generation options for supported decoding strategies."""

from logger import get_logger, setup_logging, update_log_file

log = get_logger("decoders")

DECODING_METHODS = (
    "greedy",
    "beam",
    "nucleus",
    "top_k",
    "typical",
    "min_p",
)


def decoding_options(method):
    """Return generation parameters for one supported decoding method.

    Args:
        method (str): One of the names in ``DECODING_METHODS``.

    Returns:
        dict[str, bool | int | float]: Parameters suitable for constructing a
        Transformers ``GenerationConfig``. Methods include greedy and beam
        search, and nucleus/top-k/typical/min-p sampling.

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
    if method == "top_k":
        log.debug("✅ Selected top-k sampling")
        return {
            "do_sample": True,
            "num_beams": 1,
            "temperature": 1.0,
            "top_k": 50,
            "top_p": 1.0,
        }
    if method == "typical":
        log.debug("✅ Selected typical sampling")
        return {
            "do_sample": True,
            "num_beams": 1,
            "temperature": 1.0,
            "typical_p": 0.95,
            "top_k": 0,
            "top_p": 1.0,
        }
    if method == "min_p":
        log.debug("✅ Selected min-p sampling")
        return {
            "do_sample": True,
            "num_beams": 1,
            "temperature": 1.0,
            "min_p": 0.1,
            "top_k": 0,
            "top_p": 1.0,
        }
    log.error("❌ Unknown decoding method: %s", method)
    raise ValueError("Unknown decoding method")

