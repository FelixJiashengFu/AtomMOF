from .atomic_overlap import AtomicOverlapEnergy


def __getattr__(name):
    # Lazy import: MLIPEnergy pulls in fairchem, which is only needed for MLIP steering
    if name == "MLIPEnergy":
        from .mlip import MLIPEnergy
        return MLIPEnergy
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
