"""Chat Completions transport for explicitly configured compatible endpoints.

Official schema checked against OpenAI Docs. Provider/model capability must be
declared; unsupported modality/parameter combinations fail without substitution.
"""
import base64
import hashlib
import mimetypes
import os
from pathlib import Path
from ..io import ROOT,asset_path
from ..security import validate_public_config


class Adapter:
    def __init__(self,config,out_dir):
        validate_public_config(config)
        if not config.get('base_url'):
            raise ValueError('Set an explicit base_url before making API calls; no default endpoint is assumed')
        from openai import OpenAI
        self.config=config; self.out_dir=Path(out_dir)
        key=os.environ.get(config.get('api_key_env') or 'SAILOREVAL_API_KEY')
        if not key: raise ValueError('Configured API key environment variable is unset')
        self.client=OpenAI(api_key=key,base_url=config.get('base_url'),
                           timeout=config.get('timeout_seconds',180),max_retries=config.get('network_retries',2))

    def predict(self,request,parameters):
        capabilities=set(self.config['capabilities'])
        content=[dict(type='text',text=request['prompt'])]
        if request['media'].get('image'):
            if 'vision' not in capabilities: raise ValueError('Model configuration does not support image input')
            path=asset_path(request['media']['image'])
            mime=mimetypes.guess_type(path.name)[0] or 'image/png'
            content.append(dict(type='image_url',image_url=dict(url='data:'+mime+';base64,'+base64.b64encode(path.read_bytes()).decode(),detail='high')))
        if request['media'].get('audio'):
            if 'audio_input' not in capabilities: raise ValueError('Model configuration does not support audio input')
            path=asset_path(request['media']['audio'])
            content.append(dict(type='input_audio',input_audio=dict(data=base64.b64encode(path.read_bytes()).decode(),format='wav')))
        kwargs=dict(model=self.config['model'],messages=[dict(role='user',content=content)])
        kwargs.update(parameters)
        if request['output_modality']=='audio':
            if 'audio_output' not in capabilities: raise ValueError('Model configuration does not support generated audio')
            if not self.config.get('voice'): raise ValueError('Audio output requires an explicit voice setting')
            kwargs.update(modalities=['text','audio'],audio=dict(voice=self.config['voice'],format='wav'))
        result=self.client.chat.completions.create(**kwargs)
        message=result.choices[0].message
        output=dict(response=message.content or '',provider_model=result.model,
                    usage=result.usage.model_dump() if result.usage else None,
                    finish_reason=result.choices[0].finish_reason)
        if request['output_modality']=='audio':
            audio=getattr(message,'audio',None)
            if not audio or not audio.data: raise ValueError('Provider returned no generated audio')
            folder=self.out_dir/'audio'; folder.mkdir(parents=True,exist_ok=True)
            path=folder/(hashlib.sha256(request['id'].encode()).hexdigest()[:20]+'.wav')
            path.write_bytes(base64.b64decode(audio.data))
            output.update(audio_path=str(path.resolve()),provider_audio_transcript=audio.transcript)
        return output
