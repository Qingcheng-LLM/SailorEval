"""Whisper Large-v3 -> text-model baseline for radio understanding only."""
from importlib import import_module
from .openai_chat import Adapter as ChatAdapter
from ..io import asset_path


class Adapter:
    def __init__(self,config,out_dir):
        asr=config.get('pipeline_asr')
        if not asr: raise ValueError('ASR baseline requires pipeline_asr configuration')
        module,name=asr['adapter'].split(':',1)
        self.asr=getattr(import_module(module),name)(asr)
        self.chat=ChatAdapter({**config,'capabilities':['text']},out_dir)

    def predict(self,request,parameters):
        if request['task']!='radio_understanding' or not request['media'].get('audio'):
            raise ValueError('ASR+chat baseline supports full-audio RCU only')
        transcript=self.asr.transcribe(asset_path(request['media']['audio']))
        converted={**request,'media':{},'prompt':request['prompt']+'\n\nASR transcription of the supplied audio:\n'+transcript['transcript']}
        output=self.chat.predict(converted,parameters)
        output.update(input_asr_transcript=transcript['transcript'],input_asr_model=transcript['asr_model'],
                      input_asr_revision=transcript['asr_revision'],input_asr_settings=transcript.get('asr_settings'))
        return output
