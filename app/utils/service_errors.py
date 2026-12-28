class UpstreamServiceUnavailable(Exception):
    """An external dependency unavailable"""
    pass

class UpstreamServiceTimeout(Exception):
    """An external dependency did not respond within the allowed time."""
    pass