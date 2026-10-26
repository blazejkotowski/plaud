from .synths import BaseSynth, SubbandSineSynth, SineSynth, NoiseBandSynth, HarmonicSynth, BendableNoiseBandSynth
from .spectral_sine_synth import SpectralSineSynth
from .click_synth import ClickSynth
from .stft_synth import StftSynth
from .sine_bank_synth import SineBankSynth

# Local registration of synths into the global registry
from ddsp.registry import SYNTHS

SYNTHS.add("SineSynth", SineSynth)
SYNTHS.add("NoiseBandSynth", NoiseBandSynth)
SYNTHS.add("BendableNoiseBandSynth", BendableNoiseBandSynth)
SYNTHS.add("SubbandSineSynth", SubbandSineSynth)
SYNTHS.add("HarmonicSynth", HarmonicSynth)
SYNTHS.add("SpectralSineSynth", SpectralSineSynth)
SYNTHS.add("ClickSynth", ClickSynth)
SYNTHS.add("StftSynth", StftSynth)
SYNTHS.add("SineBankSynth", SineBankSynth)
