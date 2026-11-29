"""Checkpoint-backed DreaMS loading, adapted from the retained HassounLab pipeline."""

import sys
import types
from pathlib import Path
import torch
from torch import nn


def _install_lightweight_dreams_shims():
    """Install minimal runtime shims so inference can load a DreaMS checkpoint without the full training stack."""

    # Shim the legacy classes referenced by the serialized checkpoint.
    msml = types.ModuleType("msml")
    msml_utils = types.ModuleType("msml.utils")
    msml_dformats = types.ModuleType("msml.utils.dformats")
    msml_data = types.ModuleType("msml.utils.data")

    class MsmlDataFormatA(object):
        min_file_spectra = 3
        max_ms_level = 2
        min_peaks_n = 3
        max_peaks_n = 128
        min_charge = 1
        max_charge = 1
        min_intensity_ampl = 20.0
        max_tbxic_stdev = 1e-4
        max_prec_mz = 1000.0
        max_mz = 1000.0
        high_intensity_thld = 0.1

    class MsmlSpectrumPreprocessor(object):
        pass

    msml_dformats.DataFormatA = MsmlDataFormatA
    msml_data.SpectrumPreprocessor = MsmlSpectrumPreprocessor
    msml.utils = msml_utils
    msml_utils.dformats = msml_dformats
    msml_utils.data = msml_data
    sys.modules["msml"] = msml
    sys.modules["msml.utils"] = msml_utils
    sys.modules["msml.utils.dformats"] = msml_dformats
    sys.modules["msml.utils.data"] = msml_data

    # Shim pytorch_lightning if it is not installed.
    if "pytorch_lightning" not in sys.modules:
        try:
            import pytorch_lightning  # type: ignore  # noqa: F401
        except Exception:
            pl = types.ModuleType("pytorch_lightning")

            class LightningModule(torch.nn.Module):
                def __init__(self, *args, **kwargs):
                    super().__init__()

                def save_hyperparameters(self, *args, **kwargs):
                    return None

            class LightningDataModule(object):
                pass

            class Callback(object):
                pass

            pl.LightningModule = LightningModule
            pl.LightningDataModule = LightningDataModule
            pl.Callback = Callback
            pl.seed_everything = lambda *args, **kwargs: None
            pl.Trainer = object
            pl.loggers = types.SimpleNamespace(WandbLogger=object)
            pl.callbacks = types.SimpleNamespace(
                ModelCheckpoint=object, LearningRateMonitor=object
            )
            pl.strategies = types.SimpleNamespace(DDPStrategy=object)
            sys.modules["pytorch_lightning"] = pl
            sys.modules["pytorch_lightning.loggers"] = types.SimpleNamespace(
                WandbLogger=object
            )
            sys.modules["pytorch_lightning.callbacks"] = types.SimpleNamespace(
                ModelCheckpoint=object,
                LearningRateMonitor=object,
            )

    # Shim torchmetrics if it is not installed.
    if "torchmetrics" not in sys.modules:
        try:
            import torchmetrics  # type: ignore  # noqa: F401
        except Exception:

            class _MetricBase(object):
                def __init__(self, *args, **kwargs):
                    pass

            class _MetricCollection(object):
                def __init__(self, *args, **kwargs):
                    pass

                def to(self, *args, **kwargs):
                    return self

            classification = types.SimpleNamespace(
                BinaryJaccardIndex=_MetricBase,
                BinaryRecall=_MetricBase,
                BinaryPrecision=_MetricBase,
                BinaryAccuracy=_MetricBase,
                BinaryAUROC=_MetricBase,
            )
            tm = types.ModuleType("torchmetrics")
            tm.MetricCollection = _MetricCollection
            tm.CosineSimilarity = _MetricBase
            tm.classification = classification
            tm_func = types.ModuleType("torchmetrics.functional")
            tm_func.pairwise_cosine_similarity = lambda *args, **kwargs: None
            sys.modules["torchmetrics"] = tm
            sys.modules["torchmetrics.functional"] = tm_func

    # Override the heaviest DreaMS utility modules with lightweight inference shims.
    dreams_utils_data = types.ModuleType("dreams.utils.data")

    class SpectrumPreprocessor(object):
        pass

    dreams_utils_data.SpectrumPreprocessor = SpectrumPreprocessor
    sys.modules["dreams.utils.data"] = dreams_utils_data

    dreams_utils_dformats = types.ModuleType("dreams.utils.dformats")

    class DataFormatA(object):
        min_file_spectra = 3
        max_ms_level = 2
        min_peaks_n = 3
        max_peaks_n = 128
        min_charge = 1
        max_charge = 1
        min_intensity_ampl = 20.0
        max_tbxic_stdev = 1e-4
        max_prec_mz = 1000.0
        max_mz = 1000.0
        high_intensity_thld = 0.1

    dreams_utils_dformats.DataFormatA = DataFormatA
    sys.modules["dreams.utils.dformats"] = dreams_utils_dformats

    dreams_utils_spectra = types.ModuleType("dreams.utils.spectra")
    dreams_utils_spectra.num_hot_classes = lambda max_val, bin_size, special_vals=None: (
        int(max_val / bin_size) + len(special_vals or [])
    )
    dreams_utils_spectra.to_classes = (
        lambda x, max_val=None, bin_size=None, special_vals=None: torch.zeros(
            x.shape[:-1],
            dtype=torch.long,
            device=x.device,
        )
    )
    sys.modules["dreams.utils.spectra"] = dreams_utils_spectra

    sched = types.ModuleType("dreams.models.optimization.schedulers")

    class NoamScheduler(object):
        def __init__(self, *args, **kwargs):
            pass

    sched.NoamScheduler = NoamScheduler
    sys.modules["dreams.models.optimization.schedulers"] = sched


def _load_dreams_encoder_lightweight(dreams_ckpt: str) -> nn.Module:
    """Load the serialized DreaMS backbone directly from state_dict without the Lightning training stack."""

    _install_lightweight_dreams_shims()

    from dreams.models.dreams.dreams import DreaMS as DreaMSModel  # type: ignore

    ckpt = torch.load(dreams_ckpt, map_location="cpu", weights_only=False)
    state_dict = (
        ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    )
    if not isinstance(state_dict, dict):
        raise RuntimeError("DreaMS checkpoint missing state_dict.")
    hyper_parameters = (
        ckpt.get("hyper_parameters", {}) if isinstance(ckpt, dict) else {}
    )
    args = hyper_parameters.get("args")
    spec_preproc = hyper_parameters.get("spec_preproc")
    if args is None or spec_preproc is None:
        raise RuntimeError(
            "DreaMS checkpoint missing hyper_parameters args/spec_preproc."
        )

    model = DreaMSModel(args, spec_preproc)
    model.load_state_dict(state_dict, strict=True)
    model.embed_dim = getattr(model, "d_model", getattr(model, "embed_dim", 1024))
    return model.eval()


def load_encoder(checkpoint):
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    try:
        from dreams.api import PreTrainedModel
        from dreams.models.dreams.dreams import DreaMS

        return PreTrainedModel.from_ckpt(
            ckpt_path=str(checkpoint), ckpt_cls=DreaMS, n_highest_peaks=60
        ).model.eval()
    except Exception as primary:
        try:
            return _load_dreams_encoder_lightweight(str(checkpoint))
        except Exception as fallback:
            raise RuntimeError(
                f"DreaMS checkpoint load failed: {primary}; compatibility loader: {fallback}"
            ) from fallback
