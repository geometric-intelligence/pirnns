"""
DataModules for timescales experiments.

Available datamodules:
- FlipFlopDataModule: N-bit flip-flop memory task
- SignedFlipFlopDataModule: N-bit flip-flop with signed -1/+1 targets
- SineWaveDataModule: Autonomous sine-wave generation task
- CumulativeVectorAdditionDataModule: Running sum of vector inputs
- FilteredHermiteDataModule: Matched-pole targets at distinct functional orders
- FilteredPolynomialDataModule: Filtered monomial-basis targets with analytic Hermite decomposition
- DrivenResonatorDataModule: White-noise-driven damped rotation modes
- ContextGatedMemoryDataModule: Two memories with context-dependent routing
- HermiteSineCueDataModule: Matched-frequency oscillators driven by cue features
- MultiscaleHMMDataModule: Noisy multiscale symbolic next-step prediction
- CategoricalMultiscaleHMMDataModule: Finite-data categorical HMM language task
- SequentialMNISTDataModule: MNIST images presented one row per timestep
- NullDataModule: Zero-input sequences for random/untrained network analysis
"""

from .flip_flop import FlipFlopDataModule
from .signed_flip_flop import SignedFlipFlopDataModule
from .gaussian_flip_flop_surrogate import GaussianFlipFlopSurrogateDataModule
from .sine_wave import SineWaveDataModule
from .cumulative_vector_addition import CumulativeVectorAdditionDataModule
from .filtered_hermite import FilteredHermiteDataModule
from .filtered_polynomial import FilteredPolynomialDataModule
from .driven_resonator import DrivenResonatorDataModule
from .context_gated_memory import ContextGatedMemoryDataModule
from .hermite_sine_cue import HermiteSineCueDataModule
from .multiscale_hmm import MultiscaleHMMDataModule
from .categorical_hmm import CategoricalMultiscaleHMMDataModule
from .sequential_mnist import SequentialMNISTDataModule
from .null_task import NullDataModule

__all__ = [
    "FlipFlopDataModule",
    "SignedFlipFlopDataModule",
    "GaussianFlipFlopSurrogateDataModule",
    "SineWaveDataModule",
    "CumulativeVectorAdditionDataModule",
    "FilteredHermiteDataModule",
    "FilteredPolynomialDataModule",
    "DrivenResonatorDataModule",
    "ContextGatedMemoryDataModule",
    "HermiteSineCueDataModule",
    "MultiscaleHMMDataModule",
    "CategoricalMultiscaleHMMDataModule",
    "SequentialMNISTDataModule",
    "NullDataModule",
]
