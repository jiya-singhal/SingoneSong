# app/mood.py
def describe_audio(features):
    labels = []

    if features["tempo"] < 80:
        labels.append("slow")
    elif features["tempo"] < 120:
        labels.append("moderate")
    else:
        labels.append("fast")

    if features["rms"] < 0.03:
        labels.append("soft")
    elif features["rms"] > 0.07:
        labels.append("energetic")

    if features["spectral_centroid"] > 3000:
        labels.append("bright")
    else:
        labels.append("warm")

    return labels
