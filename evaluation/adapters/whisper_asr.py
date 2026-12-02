"""Optional local Whisper Large-v3 ASR; requires user-provided checkpoint.

Install openai-whisper/torch separately in the model environment. No model is
downloaded implicitly, and the real checkpoint hash is retained in each result.
"""
from pathlib import Path
from ..io import sha256


class Adapter:
    def __init__(self,config):
        import whisper
        path=Path(config['checkpoint_path']).resolve()
        if not path.is_file(): raise ValueError('Supply an existing local Whisper Large-v3 checkpoint')
        self.revision=sha256(path)
        self.model_name=config.get('model_name','Whisper Large-v3')
        self.model=whisper.load_model(str(path),device=config.get('device','cpu'))

    def transcribe(self,path):
        result=self.model.transcribe(str(path),language='en',temperature=0,
                                     beam_size=1,fp16=False,condition_on_previous_text=False)
        return dict(transcript=result['text'],asr_model=self.model_name,asr_revision=self.revision,
                    asr_settings=dict(language='en',temperature=0,beam_size=1,fp16=False,condition_on_previous_text=False))
