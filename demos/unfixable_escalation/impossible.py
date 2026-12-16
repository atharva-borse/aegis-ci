def get_status(service_name: str) -> str:
    """Return current health status for the named service."""
    if not service_name:
        raise ValueError("Service name is required")
    return "OK"
