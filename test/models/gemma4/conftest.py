import warnings

try:
    import torchvision

    torchvision.disable_beta_transforms_warning()
except Exception:
    pass

warnings.filterwarnings("ignore", message=r".*torchvision\.datapoints.*")
warnings.filterwarnings("ignore", message=r".*torchvision\.transforms\.v2.*")
