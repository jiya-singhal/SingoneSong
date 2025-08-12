import librosa
import numpy as np
import soundfile as sf

def extract_features(filepath, sr=22050):
    """
    Extract core audio features from a given file.

    Parameters:
        filepath (str): Path to the audio file.
        sr (int): Sampling rate for loading audio.

    Returns:
        dict: {
            'tempo': Beats per minute (float),
            'spectral_centroid': Mean spectral centroid (Hz),
            'rms': Mean root mean square energy,
            'duration': Audio length in seconds,
            'zcr': Mean zero-crossing rate,
            'rolloff': Mean spectral rolloff frequency (Hz)
        }
    """
    # Load audio as mono with the given sampling rate
    y, sr = librosa.load(filepath, sr=sr, mono=True)

    # Audio duration in seconds
    duration = librosa.get_duration(y=y, sr=sr)

    # Estimate tempo (beats per minute)
    tempo = float(librosa.beat.tempo(y=y, sr=sr).mean())

    # Mean spectral centroid (brightness of sound)
    spectral_centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))

    # Mean root mean square energy (loudness)
    rms_mean = float(np.mean(librosa.feature.rms(y=y)))

    # Mean zero-crossing rate (percussiveness)
    zcr_mean = float(np.mean(librosa.feature.zero_crossing_rate(y)))

    # Mean spectral rolloff frequency (frequency below which 85% of energy lies)
    rolloff_mean = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)))

    return {
        "tempo": tempo,
        "spectral_centroid": spectral_centroid,
        "rms": rms_mean,
        "duration": duration,
        "zcr": zcr_mean,
        "rolloff": rolloff_mean,
    }
