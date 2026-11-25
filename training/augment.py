import numpy as np


MAX_CLIP_SAMPLES = 30 * 16000


def augment(audio, rng, noise=None):
    """Seeded mild transforms; callers enforce training-only use."""
    if rng.random() < 0.4:
        return audio.copy(), {"transform": "clean"}
    gain_db = float(rng.uniform(-6, 6))
    requested_rate = float(rng.uniform(0.9, 1.1))
    rate = requested_rate
    if round(len(audio) / rate) > MAX_CLIP_SAMPLES:
        # Match librosa's output-length rule and keep the whole utterance.
        rate = len(audio) / MAX_CLIP_SAMPLES
    import librosa
    changed = librosa.effects.time_stretch(audio.astype(np.float32), rate=rate) * 10**(gain_db/20)
    details = dict(transform="gain_time_stretch", gain_db=gain_db, stretch_rate=rate)
    if rate != requested_rate:
        details["requested_stretch_rate"] = requested_rate
    if noise is not None:
        if not len(noise) or np.mean(np.square(noise)) <= 1e-12:
            raise ValueError("Noise must have nonzero energy")
        snr = float(rng.uniform(10, 20))
        # Random seeded start offset so a long multi-environment noise file is sampled throughout.
        offset = int(rng.integers(0, len(noise)))
        repeated = noise[(offset + np.arange(len(changed))) % len(noise)]
        scale = np.sqrt(np.mean(changed**2)/(10**(snr/10)*np.mean(repeated**2)+1e-12))
        changed += repeated*scale
        details["snr_db"] = snr
        details["noise_offset_samples"] = offset
    peak = float(np.max(np.abs(changed)))
    if peak > 0.99:
        changed *= 0.99/peak
    return changed.astype(np.float32), details
