__all__ = ["PLBSiteFusion"]


def __getattr__(name):
    if name == "PLBSiteFusion":
        from .model import PLBSiteFusion

        return PLBSiteFusion
    raise AttributeError(name)
