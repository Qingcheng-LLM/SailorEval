"""Publication language and credential-handling regressions; no network calls."""
import json
import os
import tempfile
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import quote

from evaluation.publication import contains_han,english_release_errors
from evaluation.security import validate_public_config,validate_endpoint,safe_error
from evaluation.cli import run


class PublicReleaseTests(unittest.TestCase):
    def test_public_text_and_decoded_json_have_no_chinese(self):
        self.assertEqual(english_release_errors(),[])
        self.assertTrue(contains_han(json.loads('"\\u4e2d\\u6587"')))
        self.assertFalse(contains_han('English, 31°N, ①, M S Sh'))

    def test_inline_and_nested_credentials_rejected(self):
        marker='fixture-'+str(uuid.uuid4())
        for field in ['api_key','api-key','password','authorization','access_token','private_key','X-API-Key']:
            with self.subTest(field=field):
                with self.assertRaises(ValueError) as caught:
                    validate_public_config({'headers':{field:marker}})
                self.assertNotIn(marker,str(caught.exception))

    def test_empty_templates_and_environment_variable_names_allowed(self):
        for endpoint in [None,'','https://api.openai.com/v1']:
            validate_public_config({'base_url':endpoint,'api_key_env':'SAILOREVAL_API_KEY','api_key':''})

    def test_authenticated_urls_and_remote_plain_http_rejected(self):
        marker='fixture-'+str(uuid.uuid4())
        for url in ['https://user:'+marker+'@example.test/v1','https://example.test/v1?api_key='+marker,
                    'https://example.test/v1#'+marker,'http://example.test/v1','not-a-url']:
            with self.assertRaises(ValueError) as caught:validate_endpoint(url)
            self.assertNotIn(marker,str(caught.exception))
        for url in ['http://localhost:8080/v1','http://127.0.0.1:8000/v1','http://[::1]:8000/v1']:
            validate_endpoint(url)

    def test_environment_secret_cannot_be_copied_into_notes(self):
        marker='fixture/'+str(uuid.uuid4())+'?private=value'
        with patch.dict(os.environ,{'SAILOREVAL_TEST_CREDENTIAL':marker}):
            for value in [marker,quote(marker,safe='')]:
                with self.assertRaises(ValueError):
                    validate_public_config({'api_key_env':'SAILOREVAL_TEST_CREDENTIAL','notes':value})

    def test_blank_adapter_endpoint_cannot_fall_back_to_an_environment_host(self):
        from evaluation.adapters.openai_chat import Adapter
        with patch.dict(os.environ,{'OPENAI_BASE_URL':'https://example.test/v1'}):
            with self.assertRaisesRegex(ValueError,'explicit base_url'):
                Adapter({'base_url':'','api_key_env':'SAILOREVAL_API_KEY'},Path('.'))

    def test_raw_provider_error_text_is_not_serialized(self):
        class ProviderFailure(Exception):status_code=401
        marker='fixture-'+str(uuid.uuid4())
        error=safe_error(ProviderFailure('Rejected credential '+marker))
        self.assertNotIn(marker,json.dumps(error))
        self.assertEqual(error['error_status'],401)

    def _run_args(self,folder,config):
        path=folder/'model.local.json';path.write_text(json.dumps(config),encoding='utf8')
        return SimpleNamespace(task='maritime_english',subset='full',limit=1,mode='direct',modality='full',
                               audio_variant='clean',out=folder/'run',config=path,resume=False)

    def test_runner_rejects_secret_before_creating_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);marker='fixture-'+str(uuid.uuid4())
            args=self._run_args(folder,{'model':'fixture','model_revision':'fixture','api_key':marker})
            with patch('evaluation.cli.factory') as factory:
                with self.assertRaises(ValueError):run(args)
                factory.assert_not_called()
            self.assertFalse(args.out.exists())

    def test_runner_saved_failure_cannot_echo_credentials(self):
        marker='fixture-'+str(uuid.uuid4())
        class FailingAdapter:
            def __init__(self,config,out):pass
            def predict(self,request,parameters):raise RuntimeError('Credential rejected: '+marker)
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            config={'model':'fixture','model_revision':'fixture','adapter':'fixture:Adapter','capabilities':['text']}
            args=self._run_args(folder,config)
            with patch('evaluation.cli.factory',return_value=FailingAdapter):self.assertEqual(run(args),0)
            for path in args.out.iterdir():self.assertNotIn(marker,path.read_text(encoding='utf8'))

    def test_adapter_initialization_error_omits_raw_details(self):
        marker='fixture-'+str(uuid.uuid4())
        with tempfile.TemporaryDirectory() as directory:
            config={'model':'fixture','model_revision':'fixture','adapter':'fixture:Adapter','capabilities':['text']}
            args=self._run_args(Path(directory),config)
            with patch('evaluation.cli.factory',side_effect=RuntimeError(marker)):
                with self.assertRaises(ValueError) as caught:run(args)
            self.assertNotIn(marker,str(caught.exception))


if __name__=='__main__':unittest.main()
