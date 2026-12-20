from types import SimpleNamespace
import threading
import unittest
from unittest.mock import Mock

import numpy as np
from dl_voice_agent.lab import LabModels, LANES


class LabModeTest(unittest.TestCase):
    def test_same_options_across_lanes(self):
        lab = LabModels.__new__(LabModels)
        lab.models = {l.key: Mock() for l in LANES}
        lab.locks = {l.key: threading.Lock() for l in LANES}
        audio = np.zeros(16000, dtype=np.float32)
        for mode, hint in [("auto",None),("diagnostic-ur","ur"),("diagnostic-en","en"),("auto",None)]:
            options = []
            for lane in LANES:
                model = lab.models[lane.key]
                model.transcribe.return_value = ([], SimpleNamespace(language=hint or "en", language_probability=.5))
                event = lab.decode(lane.key, audio, True, mode)
                self.assertEqual(event["mode"],mode)
                self.assertEqual(event["probability"],None if hint else .5)
                self.assertIs(model.transcribe.call_args.args[0],audio)
                options.append(model.transcribe.call_args.kwargs)
            self.assertEqual(options, [dict(language=hint, task="transcribe", beam_size=1,
                                           temperature=0.0, condition_on_previous_text=False,
                                           vad_filter=options[0]["vad_filter"])] * 3)
